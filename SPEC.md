# Spec: CausalTwin™ — Full-Stack Continuous Causal Digital Twin Platform

## Objective
Build **CausalTwin**, a full-stack Causal Digital Twin platform that moves beyond Level 1 observational correlation ($P(Y \mid X)$) to Pearl's Level 2 interventions ($P(Y \mid \text{do}(X = x))$) and Level 3 counterfactuals.

Conventional predictive maintenance models identify that a failure is likely, but confuse high-correlation downstream symptoms (e.g., exhaust pressure or vibration sensor $Z$) with true upstream controllable root causes (e.g., coolant/intake valve $X$). Intervening on a symptom yields zero system recovery.

**CausalTwin** delivers a complete full-stack system comprising:
1. **Causal AI Engine (`causaltwin/`):**
   - Ingests heterogeneous continuous time-series telemetry and asynchronous discrete events via decaying intensity kernels.
   - Discovers dynamic time-lagged Directed Acyclic Graphs (DAGs) under domain tier/acyclicity constraints.
   - Fits Structural Causal Models (SCMs) supporting Pearl's graphical surgery (`do`-calculus) to separate correlation from interventional causality.
   - Simulates multi-horizon forward "what-if" trajectories with Monte Carlo uncertainty envelopes.
   - Prescribes Pareto-minimal actionable recourse: the smallest controllable actuator adjustment that brings failure risk below a target safety threshold.
   - Validates recommendations via automated falsification/refutation checks (placebo treatment, confounder sensitivity, and protective Risk Ratio E-value with $\text{RR}^* = 1/\text{RR}$ when $\text{RR} < 1$).
2. **Backend API & Persistence (`backend/`):**
   - FastAPI REST + WebSocket server exposing causal discovery, `do`-calculus simulation, minimal recourse optimization, refutation audits, and live/replay telemetry streaming.
   - Local DuckDB / SQLite persistence for telemetry runs, discovered DAG snapshots, and intervention audit logs.
3. **Interactive Web Dashboard (`frontend/`):**
   - Next.js (App Router + TypeScript + Tailwind CSS) application providing:
     - Interactive Causal DAG explorer (upstream root causes vs. downstream symptoms, edge weights, time lags).
     - Live/replay multi-channel telemetry & failure hazard chart.
     - Interactive **What-If Intervention Lab** (sliders for `do(Actuator X = v)` vs. `do(Symptom Z = v)` with real-time Monte Carlo rollout comparison).
     - Prescriptive Minimal Recourse & Confidence/Refutation panel (natural-language diagnostics, placebo & sensitivity scores).

---

## Tech Stack

### 1. Core Causal AI Engine (`causaltwin/`)
- **Language:** Python 3.11+ (verified on Python 3.14.3)
- **Scientific & Causal Libraries:**
  - `numpy`, `scipy`, `pandas`, `scikit-learn`, `networkx`
  - **External Causal/ML Libraries (integrated where Python 3.14 compatible, with native NumPy/SciPy fallbacks if any C-extension wheel is unavailable):**
    - `dowhy` (Graphical Causal Models / refutation adapters)
    - `tigramite` (PCMCI+ time-series causal discovery adapter)
    - `torch` (neural structural mechanism / continuous-time adapter)
- **Offline Plotting:** `matplotlib` (for `main_demo.py` static PNG exports)

### 2. Backend API & Persistence (`backend/`)
- **Framework:** `fastapi` + `uvicorn` (REST + WebSocket)
- **Validation & Config:** `pydantic` v2, `pydantic-settings`
- **Storage:** `duckdb` (analytical telemetry & time-series queries) + `sqlite3` / SQLAlchemy (run metadata & intervention audit logs)

### 3. Frontend Web App (`frontend/`)
- **Framework:** Next.js (App Router, TypeScript) — verified Node `v24.14.0`, npm `11.17.0`
- **Styling:** Tailwind CSS
- **Visualization:** Interactive SVG / React Flow for the Causal DAG + Recharts (or Chart.js) for telemetry and Monte Carlo what-if rollout curves
- **State / Data Fetching:** Native `fetch` + WebSocket client for live telemetry/simulation streaming

### 4. Testing & Code Quality
- **Python:** `pytest`, `pytest-cov`, `httpx` (FastAPI `TestClient`), `ruff`
- **Frontend:** `vitest` / Jest + React Testing Library, `eslint`, `tsc --noEmit`

---

## Commands
```bash
# 1. Python Engine & Backend Setup
pip install -e ".[dev]"

# 2. Run CLI End-to-End Demo (generates PNGs + standalone HTML)
python main_demo.py

# 3. Start FastAPI Backend (REST + WebSocket on port 8000)
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

# 4. Frontend Setup & Dev Server (port 3000)
cd frontend && npm install && npm run dev

# 5. Python Tests & Linting
pytest --cov=causaltwin --cov=backend --cov-report=term-missing
ruff check causaltwin backend tests main_demo.py
ruff format --check causaltwin backend tests main_demo.py

# 6. Frontend Typecheck, Lint & Build
cd frontend && npm run lint && npx tsc --noEmit && npm run build
```

---

## Project Structure
```text
SpectoV/
├── pyproject.toml                  # Python package, dependencies, ruff & pytest config
├── main_demo.py                    # Standalone CLI demonstration & PNG/HTML export
├── causaltwin/                     # Core Causal AI Engine
│   ├── __init__.py
│   ├── benchmark_data.py           # Synthetic cyber-physical failure scenario + ground-truth DAG
│   ├── ingestion.py                # Multi-channel telemetry & discrete event kernel sync
│   ├── discovery.py                # Dynamic time-lagged DAG discovery (native + Tigramite adapter)
│   ├── scm.py                      # Structural Causal Model & DoEngine (native + DoWhy/Torch adapters)
│   ├── simulator.py                # Multi-horizon what-if rollout simulator with Monte Carlo bounds
│   ├── recommender.py              # Minimal actionable recourse optimizer under safety constraints
│   ├── explanation.py              # Natural-language diagnostics & falsification suite
│   └── visualizer.py               # Static PNG & standalone HTML export for CLI mode
├── backend/                        # FastAPI REST + WebSocket Service
│   ├── __init__.py
│   ├── main.py                     # FastAPI app, CORS, lifespan, router mounting
│   ├── schemas.py                  # Pydantic request/response models
│   ├── db.py                       # DuckDB telemetry store & SQLite run/audit persistence
│   ├── service.py                  # Orchestration layer connecting API to causaltwin engine
│   └── routers/
│       ├── telemetry.py            # /api/telemetry, /ws/stream
│       ├── causal.py               # /api/discover, /api/graph
│       ├── simulate.py             # /api/simulate (what-if do-calculus)
│       └── recommend.py            # /api/recommend, /api/explain
├── frontend/                       # Next.js App Router + TypeScript + Tailwind CSS
│   ├── package.json
│   ├── tsconfig.json
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx
│   │   │   └── page.tsx            # Main CausalTwin Command Center
│   │   ├── components/
│   │   │   ├── CausalGraphView.tsx # Interactive DAG (root cause vs symptom highlighting)
│   │   │   ├── TelemetryChart.tsx  # Multi-channel time-series & failure hazard plot
│   │   │   ├── WhatIfLab.tsx       # Intervention sliders (do(X) vs do(Z)) + MC rollout chart
│   │   │   ├── RecoursePanel.tsx   # Minimal recourse card + refutation/E-value badges
│   │   │   └── RunControls.tsx     # Scenario selector, discovery trigger, WebSocket status
│   │   └── lib/
│   │       └── api.ts              # Typed REST & WebSocket client
├── tests/                          # Python unit, API, and end-to-end tests
├── visualizations/                 # Generated PNGs and HTML from main_demo.py
├── RESEARCH/                       # Existing research docs, audit, and reference artifacts
├── PS.md
├── dataset.md
├── README.md
└── SPEC.md
```

---

## Code Style
- **Python (`causaltwin/`, `backend/`):** Type hints on all public functions, NumPy/Google-style docstrings, explicit `seed` / `np.random.Generator` for reproducibility, `ruff` (PEP 8, 100-char line length).
- **TypeScript (`frontend/`):** Strict TypeScript (`strict: true`), functional React components, typed API contracts matching `backend/schemas.py`.

Example backend schema + engine contract:
```python
from pydantic import BaseModel, Field


class InterventionRequest(BaseModel):
    """Request payload for Pearl do-calculus what-if simulation."""

    run_id: str
    variable: str
    delta_pct: float = Field(..., ge=-90.0, le=200.0)
    horizon_steps: int = Field(default=30, ge=5, le=200)
    n_rollouts: int = Field(default=100, ge=10, le=1000)
```

---

## Testing Strategy
- **Python (`pytest` + `pytest-cov`, target $\ge 85\%$ coverage):**
  1. **Engine Unit Tests:** `ingestion`, `discovery` (zero cycles, tier constraints, parent recovery), `scm` (`do(X=x)` severs incoming edges), `simulator` (`p05 <= mean <= p95`), `recommender` (controllable actuators only, risk below threshold), `explanation` (placebo $\approx 0$, protective E-value uses $\text{RR}^* = 1/\text{RR}$).
  2. **Backend API Tests:** FastAPI `TestClient` tests for all REST endpoints (`/api/discover`, `/api/simulate`, `/api/recommend`, `/api/explain`, `/api/telemetry`) and WebSocket `/ws/stream` + DuckDB/SQLite persistence.
  3. **End-to-End Pipeline Test:** Verify `Actuator X` achieves substantial risk reduction while `Symptom Z` achieves $\approx 0\%$ risk reduction, and `main_demo.py` exports all 4 visualization files.
- **Frontend (`frontend/`):**
  - `tsc --noEmit`, `npm run lint`, and `npm run build` must pass with zero errors.
  - Component/unit tests for API client & What-If/Recourse rendering logic.

---

## Boundaries
- **Always:**
  - Validate that discovered graphs are strict DAGs (`nx.is_directed_acyclic_graph`) before fitting SCMs.
  - Enforce domain controllability constraints in `recommender.py` (never recommend intervening on read-only symptoms or failure nodes).
  - Run `pytest`, `ruff check`, `tsc --noEmit`, and `npm run build` before marking tasks complete.
  - Provide graceful fallbacks if an external causal package (`tigramite`, `dowhy`, `torch`) lacks a compatible wheel on Python 3.14.
- **Ask First:**
  - Adding external cloud services, Docker Compose databases (PostgreSQL/Kafka), or auth/login layers.
  - Modifying existing files under `RESEARCH/`.
- **Never:**
  - Hardcode or fabricate simulation metrics in the backend, frontend, or `main_demo.py`.
  - Use uninverted Risk Ratio ($\text{RR} < 1$) in protective E-value calculations.
  - Commit secrets, `.env` files, or `node_modules/`.

---

## Success Criteria
1. **Causal Engine:** On the synthetic valve-stiction/failure benchmark, `discovery` + `scm` identifies `Actuator X` as a true upstream driver with substantial interventional risk reduction, while `Symptom Z` shows $\approx 0\%$ interventional risk reduction.
2. **Backend:** `uvicorn backend.main:app` serves all REST & WebSocket endpoints, persists runs/telemetry in DuckDB/SQLite, and passes all FastAPI integration tests.
3. **Frontend:** `npm run dev` / `npm run build` serves a responsive Next.js dashboard where users can inspect the interactive DAG, scrub or stream telemetry, test `do(Actuator X)` vs `do(Symptom Z)` interventions live, and view minimal recourse + refutation confidence.
4. **CLI Demo:** `python main_demo.py` runs end-to-end in $< 30\text{s}$ and outputs all 3 PNGs and `causaltwin_dashboard.html` under `visualizations/`.
5. **Quality Gates:** Python tests pass with $\ge 85\%$ coverage, `ruff` passes cleanly, and Next.js `tsc --noEmit` + `npm run build` succeed.

---

## Open Questions
1. **External Causal Library Compatibility:** Python 3.14.3 is currently active in your environment. If `tigramite` or `dowhy` fails to build/install on Python 3.14, should we automatically use our native NumPy/SciPy/NetworkX implementations as the primary engine while keeping the adapter interfaces ready?
2. **Dataset Support:** Should v1 include only the synthetic benchmark scenario + custom CSV/JSON upload in the UI, or also pre-bundle a sample Tennessee Eastman / C-MAPSS CSV?
