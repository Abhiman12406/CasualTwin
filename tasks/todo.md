# CausalTwin™ Task Breakdown (`tasks/todo.md`)

---

## Phase 1: Foundation & Ingestion

## Task 1: Scaffold Python project and dev tooling
**Description:** Create `pyproject.toml` with core dependencies (`numpy`, `scipy`, `pandas`, `scikit-learn`, `networkx`, `matplotlib`, `fastapi`, `uvicorn`, `duckdb`, `pydantic`, `pydantic-settings`), optional causal extras (`dowhy`, `tigramite`, `torch`), and dev tools (`pytest`, `pytest-cov`, `httpx`, `ruff`). Create initial package directories (`causaltwin/`, `backend/`, `tests/`).

**Acceptance criteria:**
- [ ] `pyproject.toml` installs cleanly with `pip install -e ".[dev]"`
- [ ] `ruff check` and `pytest` execute without configuration errors

**Verification:**
- [ ] Build succeeds: `pip install -e ".[dev]"`
- [ ] Tests/Lint pass: `ruff check .`

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`
- `causaltwin/__init__.py`
- `backend/__init__.py`
- `tests/__init__.py`

**Estimated scope:** Small (3-4 files)

---

## Task 2: Implement synthetic cyber-physical failure benchmark
**Description:** Build `causaltwin/benchmark_data.py` to generate deterministic multivariate continuous telemetry (e.g., `Actuator_X`, `Feed_Rate`, `Machine_Temp`, `Symptom_Z`, `Failure_Risk`, `Failure_Event`) and asynchronous discrete events with a known ground-truth causal DAG where `Actuator_X` drives `Machine_Temp -> Failure_Event` and `Machine_Temp -> Symptom_Z` (downstream symptom).

**Acceptance criteria:**
- [ ] Generator returns continuous DataFrame, discrete event DataFrame, ground-truth `nx.DiGraph`, and node metadata (controllable vs. read-only symptom)
- [ ] Fixed `seed` produces bit-for-bit reproducible datasets

**Verification:**
- [ ] Tests pass: `pytest tests/test_benchmark_data.py`
- [ ] Lint passes: `ruff check causaltwin/benchmark_data.py tests/test_benchmark_data.py`

**Dependencies:** Task 1

**Files likely touched:**
- `causaltwin/benchmark_data.py`
- `tests/test_benchmark_data.py`

**Estimated scope:** Small (2 files)

---

## Task 3: Implement dual-stream telemetry and event ingestion
**Description:** Build `causaltwin/ingestion.py` to synchronize multi-channel continuous telemetry with asynchronous discrete point-process events using exponential Hawkes-style decay kernels, outputting a unified time-indexed feature matrix ready for causal discovery.

**Acceptance criteria:**
- [ ] Discrete events map onto continuous time grid via configurable exponential decay half-life
- [ ] Missing/irregular timestamps are handled cleanly without NaN propagation

**Verification:**
- [ ] Tests pass: `pytest tests/test_ingestion.py`
- [ ] Lint passes: `ruff check causaltwin/ingestion.py tests/test_ingestion.py`

**Dependencies:** Task 2

**Files likely touched:**
- `causaltwin/ingestion.py`
- `tests/test_ingestion.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint: After Tasks 1-3
- [x] `pytest tests/test_benchmark_data.py tests/test_ingestion.py` passes
- [x] `ruff check causaltwin tests` passes with zero errors

---

## Phase 2: Core Causal AI Engine (`causaltwin/`)

## Task 4: Implement dynamic time-lagged DAG discovery
**Description:** Build `causaltwin/discovery.py` to discover time-lagged and instantaneous causal DAGs using partial correlation tests + autoregressive scoring under domain tier constraints (e.g., exogenous/actuators before states, states before symptoms/failures), enforcing strict acyclicity (`nx.is_directed_acyclic_graph`). Include an optional `tigramite` PCMCI+ adapter when installed.

**Acceptance criteria:**
- [ ] Discovered graph is guaranteed to be a valid DAG (`nx.is_directed_acyclic_graph(G) == True`)
- [ ] Respects forbidden/tier constraints and recovers `Actuator_X -> Machine_Temp -> Failure_Risk` on benchmark data

**Verification:**
- [ ] Tests pass: `pytest tests/test_discovery.py`
- [ ] Lint passes: `ruff check causaltwin/discovery.py tests/test_discovery.py`

**Dependencies:** Task 3

**Files likely touched:**
- `causaltwin/discovery.py`
- `tests/test_discovery.py`

**Estimated scope:** Small (2 files)

---

## Task 5: Implement Structural Causal Model and Pearl `DoEngine`
**Description:** Build `causaltwin/scm.py` to fit structural equations $X_i = f_i(\text{PA}_i, U_i)$ (Ridge/logistic regressions with optional `dowhy`/`torch` adapters) over a validated DAG and implement Pearl's graphical surgery (`do(X = x)`), severing incoming edges to intervened variables and propagating effects in topological order.

**Acceptance criteria:**
- [ ] `do(X = x)` severs all incoming edges to `X` while leaving non-descendant ancestors unchanged
- [ ] `do(Actuator_X)` changes downstream `Machine_Temp` and `Failure_Risk`, whereas `do(Symptom_Z)` produces ~0% change in `Failure_Risk`

**Verification:**
- [ ] Tests pass: `pytest tests/test_scm.py`
- [ ] Lint passes: `ruff check causaltwin/scm.py tests/test_scm.py`

**Dependencies:** Task 4

**Files likely touched:**
- `causaltwin/scm.py`
- `tests/test_scm.py`

**Estimated scope:** Small (2 files)

---

## Task 6: Implement multi-horizon Monte Carlo what-if simulator
**Description:** Build `causaltwin/simulator.py` to roll out forward trajectories over horizon $H$ under baseline and candidate `do(variable = value)` interventions, computing mean trajectories and Monte Carlo percentile envelopes (`p05`, `p50`, `p95`).

**Acceptance criteria:**
- [ ] Output trajectories satisfy `p05 <= mean <= p95` at every horizon step
- [ ] Fixed `seed` yields deterministic rollout curves

**Verification:**
- [ ] Tests pass: `pytest tests/test_simulator.py`
- [ ] Lint passes: `ruff check causaltwin/simulator.py tests/test_simulator.py`

**Dependencies:** Task 5

**Files likely touched:**
- `causaltwin/simulator.py`
- `tests/test_simulator.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint: After Tasks 4-6
- [ ] `pytest tests/test_discovery.py tests/test_scm.py tests/test_simulator.py` passes
- [ ] Correlation vs. intervention separation verified programmatically

---

## Task 7: Implement constrained minimal recourse recommender
**Description:** Build `causaltwin/recommender.py` to search over controllable actuators (excluding read-only symptoms and failure nodes) for the smallest adjustment $\min \|\Delta u\|$ that reduces predicted failure probability below `safety_threshold` (default `0.20`) within actuator bounds.

**Acceptance criteria:**
- [ ] Never recommends intervening on non-controllable symptoms (e.g., `Symptom_Z`)
- [ ] Recommended intervention reduces failure probability below `safety_threshold` with minimal magnitude

**Verification:**
- [ ] Tests pass: `pytest tests/test_recommender.py`
- [ ] Lint passes: `ruff check causaltwin/recommender.py tests/test_recommender.py`

**Dependencies:** Task 6

**Files likely touched:**
- `causaltwin/recommender.py`
- `tests/test_recommender.py`

**Estimated scope:** Small (2 files)

---

## Task 8: Implement explanation and falsification/refutation suite
**Description:** Build `causaltwin/explanation.py` to generate natural-language root-cause diagnostics, run placebo-treatment and random-common-cause confounder sensitivity tests, and compute the protective E-value using $\text{RR}^* = 1/\text{RR}$ when $\text{RR} < 1$.

**Acceptance criteria:**
- [ ] Placebo treatment effect is near zero on benchmark data
- [ ] Protective E-value always returns a finite real float $\ge 1.0$ (never complex/NaN)

**Verification:**
- [ ] Tests pass: `pytest tests/test_explanation.py`
- [ ] Lint passes: `ruff check causaltwin/explanation.py tests/test_explanation.py`

**Dependencies:** Task 7

**Files likely touched:**
- `causaltwin/explanation.py`
- `tests/test_explanation.py`

**Estimated scope:** Small (2 files)

---

## Task 9: Implement CLI visualizer, `main_demo.py`, and end-to-end test
**Description:** Build `causaltwin/visualizer.py` to export `telemetry_timeseries.png`, `correlation_vs_intervention.png`, `what_if_simulation_rollouts.png`, and standalone `causaltwin_dashboard.html` under `visualizations/`. Implement `main_demo.py` and `tests/test_end_to_end.py`.

**Acceptance criteria:**
- [ ] `python main_demo.py` completes in < 30s and generates all 4 files in `visualizations/`
- [ ] `tests/test_end_to_end.py` verifies all pipeline metrics and artifact generation in a temp directory

**Verification:**
- [ ] Run demo: `python main_demo.py`
- [ ] Tests pass: `pytest --cov=causaltwin --cov-report=term-missing`

**Dependencies:** Task 8

**Files likely touched:**
- `causaltwin/visualizer.py`
- `main_demo.py`
- `tests/test_end_to_end.py`

**Estimated scope:** Medium (3 files)

---

## Checkpoint: After Tasks 7-9 (Core Engine Complete)
- [ ] `pytest --cov=causaltwin` >= 85% coverage
- [ ] `python main_demo.py` runs cleanly and produces all 4 artifacts
- [ ] `ruff check` passes cleanly

---

## Phase 3: Backend API & Persistence (`backend/`)

## Task 10: Implement DuckDB/SQLite persistence and Pydantic schemas
**Description:** Build `backend/schemas.py` (Pydantic v2 models for telemetry, DAG nodes/edges, simulation requests/responses, recourse, and explanations) and `backend/db.py` (DuckDB `telemetry_points` + `discrete_events` tables and SQLite `runs`, `causal_graphs`, `intervention_audits` tables per `tasks/database_integration_plan.md`).

**Acceptance criteria:**
- [ ] Schemas validate all bounds (e.g., `delta_pct`, `horizon_steps`, `n_rollouts`)
- [ ] `db.py` cleanly initializes tables, writes/queries telemetry in DuckDB, and logs runs/interventions in SQLite

**Verification:**
- [ ] Tests pass: `pytest tests/test_backend_db.py`
- [ ] Lint passes: `ruff check backend/db.py backend/schemas.py tests/test_backend_db.py`

**Dependencies:** Task 9

**Files likely touched:**
- `backend/schemas.py`
- `backend/db.py`
- `tests/test_backend_db.py`

**Estimated scope:** Medium (3 files)

---

## Task 10b: Implement Benchmark Dataset Loaders (`causaltwin/datasets/`)
**Description:** Build `causaltwin/datasets/` loaders for Tennessee Eastman Process (TEP 53 channels), NASA C-MAPSS (21 sensors + RUL hazard), and SWaT (51 sensors/actuators) plus custom CSV ingestion per `tasks/database_integration_plan.md`, tested against lightweight fixture CSVs.

**Acceptance criteria:**
- [ ] Loaders normalize continuous/event streams and return controllable actuator vs. symptom metadata
- [ ] All loaders pass unit tests on fixture CSVs with zero NaN propagation

**Verification:**
- [ ] Tests pass: `pytest tests/test_datasets.py`
- [ ] Lint passes: `ruff check causaltwin/datasets tests/test_datasets.py`

**Dependencies:** Task 10

**Files likely touched:**
- `causaltwin/datasets/__init__.py`
- `causaltwin/datasets/loaders.py`
- `tests/test_datasets.py`

**Estimated scope:** Medium (3 files)

---

## Task 11: Implement FastAPI app, service layer, and telemetry/causal routers
**Description:** Build `backend/service.py` (orchestrating `causaltwin` + `db.py`), `backend/main.py` (FastAPI app, CORS for localhost:3000, healthcheck), `backend/routers/telemetry.py` (`/api/runs`, `/api/telemetry`), and `backend/routers/causal.py` (`/api/discover`, `/api/graph`).

**Acceptance criteria:**
- [ ] `POST /api/runs/benchmark` creates a persisted run and returns run metadata
- [ ] `POST /api/discover` and `GET /api/graph/{run_id}` return valid DAG nodes, edges, and correlation vs. causal scores

**Verification:**
- [ ] Tests pass: `pytest tests/test_api_causal.py`
- [ ] Lint passes: `ruff check backend tests`

**Dependencies:** Task 10

**Files likely touched:**
- `backend/main.py`
- `backend/service.py`
- `backend/routers/__init__.py`
- `backend/routers/telemetry.py`
- `backend/routers/causal.py`
- `tests/test_api_causal.py`

**Estimated scope:** Medium (5 files)

---

## Task 12: Implement simulate, recommend routers, and WebSocket stream
**Description:** Build `backend/routers/simulate.py` (`POST /api/simulate`), `backend/routers/recommend.py` (`POST /api/recommend`, `POST /api/explain`), and WebSocket `/ws/stream/{run_id}` in `backend/routers/telemetry.py` for live/replay telemetry streaming.

**Acceptance criteria:**
- [ ] `POST /api/simulate` returns baseline vs. intervened Monte Carlo trajectories and logs the simulation
- [ ] `POST /api/recommend` and `POST /api/explain` return minimal recourse and refutation/E-value metrics
- [ ] WebSocket `/ws/stream/{run_id}` streams telemetry frames cleanly

**Verification:**
- [ ] Tests pass: `pytest --cov=causaltwin --cov=backend --cov-report=term-missing`
- [ ] Lint passes: `ruff check causaltwin backend tests main_demo.py`

**Dependencies:** Task 11

**Files likely touched:**
- `backend/routers/simulate.py`
- `backend/routers/recommend.py`
- `backend/routers/telemetry.py`
- `backend/main.py`
- `tests/test_api_simulate_recommend.py`

**Estimated scope:** Medium (5 files)

---

## Checkpoint: After Tasks 10-12 (Backend API Complete)
- [ ] `pytest --cov=causaltwin --cov=backend` >= 85% coverage
- [ ] `uvicorn backend.main:app` serves `/docs` and all REST/WS endpoints cleanly

---

## Phase 4: Frontend Web App (`frontend/`)

## Task 13: Scaffold Next.js app and typed API/WebSocket client
**Description:** Initialize Next.js (App Router, TypeScript, Tailwind CSS) in `frontend/` and create `frontend/src/lib/api.ts` with TypeScript interfaces matching `backend/schemas.py` and typed REST + WebSocket helpers.

**Acceptance criteria:**
- [ ] `frontend/` builds cleanly with `npm run build` and `tsc --noEmit`
- [ ] `api.ts` exports typed methods for runs, discovery, simulation, recommendation, explanation, and WS streaming

**Verification:**
- [ ] Build succeeds: `cd frontend && npx tsc --noEmit && npm run build`
- [ ] Lint passes: `cd frontend && npm run lint`

**Dependencies:** Task 12

**Files likely touched:**
- `frontend/package.json`
- `frontend/tsconfig.json`
- `frontend/src/lib/api.ts`
- `frontend/src/app/layout.tsx`

**Estimated scope:** Medium (4 files)

---

## Task 14: Build RunControls, TelemetryChart, and CausalGraphView components
**Description:** Build `RunControls.tsx` (benchmark run trigger, scenario/seed controls, WS connection badge), `TelemetryChart.tsx` (multi-channel time-series & failure hazard chart), and `CausalGraphView.tsx` (interactive SVG DAG showing upstream actuators, state nodes, downstream symptoms, edge weights, and lags).

**Acceptance criteria:**
- [ ] Clicking a node in `CausalGraphView` selects it as the active intervention target
- [ ] `TelemetryChart` renders real API telemetry and updates on WebSocket frames

**Verification:**
- [ ] Typecheck & Build: `cd frontend && npx tsc --noEmit && npm run lint && npm run build`

**Dependencies:** Task 13

**Files likely touched:**
- `frontend/src/components/RunControls.tsx`
- `frontend/src/components/TelemetryChart.tsx`
- `frontend/src/components/CausalGraphView.tsx`

**Estimated scope:** Medium (3 files)

---

## Task 15: Build WhatIfLab, RecoursePanel, and wire Command Center
**Description:** Build `WhatIfLab.tsx` (variable selector, `delta_pct` slider, `do(Actuator X)` vs `do(Symptom Z)` quick-compare, Monte Carlo `p05`/`mean`/`p95` rollout chart), `RecoursePanel.tsx` (minimal recourse recommendation, natural-language explanation, placebo & E-value refutation badges), and integrate all panels in `frontend/src/app/page.tsx`.

**Acceptance criteria:**
- [ ] Users can run a benchmark, view the discovered DAG, test interventions live, and inspect minimal recourse + refutation confidence
- [ ] Zero TypeScript, ESLint, or Next.js build errors

**Verification:**
- [ ] Build & Lint: `cd frontend && npx tsc --noEmit && npm run lint && npm run build`
- [ ] Manual check: Start `uvicorn backend.main:app` + `npm run dev` and verify full end-to-end flow in browser

**Dependencies:** Task 14

**Files likely touched:**
- `frontend/src/components/WhatIfLab.tsx`
- `frontend/src/components/RecoursePanel.tsx`
- `frontend/src/app/page.tsx`

**Estimated scope:** Medium (3 files)

---

## Checkpoint: After Tasks 13-15 (Full-Stack Complete)
- [ ] All Python tests pass (`pytest --cov=causaltwin --cov=backend`) with >= 85% coverage
- [ ] `ruff check` and `ruff format --check` pass
- [ ] Frontend `npx tsc --noEmit`, `npm run lint`, and `npm run build` pass
- [ ] End-to-end full-stack workflow verified live
