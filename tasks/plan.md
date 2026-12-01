# Implementation Plan: CausalTwin™ Full-Stack Platform

## Overview
Build the complete full-stack **CausalTwin** platform per [SPEC.md](../SPEC.md):
1. A deterministic, testable Python Causal AI Engine (`causaltwin/`) covering dual-stream ingestion, dynamic time-lagged DAG discovery, Pearl `do`-calculus SCMs, Monte Carlo what-if simulation, constrained minimal recourse, refutation/E-value safety checks, and CLI visualization exports (`main_demo.py`).
2. A FastAPI REST + WebSocket backend (`backend/`) backed by DuckDB (telemetry/time-series) and SQLite (run metadata & intervention audit logs).
3. A Next.js (App Router, TypeScript, Tailwind CSS) interactive Command Center (`frontend/`) with a live Causal DAG explorer, telemetry/hazard plots, What-If Intervention Lab, and Minimal Recourse & Refutation panel.

## Architecture Decisions
- **Adapter Pattern for External Causal Libraries:** Python 3.14.3 is active in the workspace. `causaltwin/discovery.py` and `causaltwin/scm.py` will define clean internal interfaces with native NumPy/SciPy/NetworkX/scikit-learn implementations as the guaranteed baseline, and optional adapters for `tigramite`, `dowhy`, and `torch` when compatible wheels are present.
- **Dual Local Persistence (`DuckDB` + `SQLite`):** DuckDB handles analytical time-series queries and windowed aggregations efficiently; SQLite stores structured run metadata, discovered DAG JSON snapshots, and intervention audit records.
- **Pure Engine vs. I/O Separation:** All mathematical modules in `causaltwin/` operate purely on in-memory NumPy/Pandas/NetworkX objects; disk/HTML/PNG exports live in `causaltwin/visualizer.py`, and HTTP/DB concerns live in `backend/`.
- **Protective E-Value Formulation:** Per `RESEARCH/FACT_CHECK_AUDIT.md`, protective interventions ($\text{RR} < 1$) invert the Risk Ratio ($\text{RR}^* = 1/\text{RR}$) before computing the VanderWeele–Ding E-value so values remain real and mathematically sound.

## Task List

### Phase 1: Foundation & Ingestion
- [ ] Task 1: Scaffold Python project (`pyproject.toml`), dev tooling (`ruff`, `pytest`), and package directories
- [ ] Task 2: Implement synthetic cyber-physical failure benchmark (`causaltwin/benchmark_data.py`)
- [ ] Task 3: Implement dual-stream telemetry & discrete event ingestion (`causaltwin/ingestion.py`)

### Checkpoint: Foundation
- [ ] `pytest` passes for `benchmark_data` and `ingestion`; `ruff check` passes cleanly

### Phase 2: Core Causal AI Engine (`causaltwin/`)
- [ ] Task 4: Implement dynamic time-lagged DAG discovery (`causaltwin/discovery.py`)
- [ ] Task 5: Implement Structural Causal Model & `DoEngine` (`causaltwin/scm.py`)
- [ ] Task 6: Implement multi-horizon Monte Carlo what-if simulator (`causaltwin/simulator.py`)

### Checkpoint: Discovery, SCM & Simulation
- [ ] `pytest` passes for `discovery`, `scm`, and `simulator`; `do(Actuator X)` vs `do(Symptom Z)` divergence verified

- [ ] Task 7: Implement constrained minimal recourse optimizer (`causaltwin/recommender.py`)
- [ ] Task 8: Implement explanation & falsification/refutation suite (`causaltwin/explanation.py`)
- [ ] Task 9: Implement CLI visualizer (`causaltwin/visualizer.py`), `main_demo.py`, and end-to-end test

### Checkpoint: Complete Causal Engine & CLI Demo
- [ ] `python main_demo.py` completes in < 30s and outputs all 4 visualization files
- [ ] `pytest --cov=causaltwin` passes with >= 85% coverage

### Phase 3: Backend API & Persistence (`backend/`)
- [ ] Task 10: Implement DuckDB/SQLite persistence (`backend/db.py`) and Pydantic schemas (`backend/schemas.py`)
- [ ] Task 11: Implement FastAPI app (`backend/main.py`), service layer (`backend/service.py`), and telemetry/causal routers
- [ ] Task 12: Implement simulate/recommend routers and WebSocket `/ws/stream`

### Checkpoint: Backend API Complete
- [ ] `pytest --cov=causaltwin --cov=backend` passes with >= 85% coverage
- [ ] `uvicorn backend.main:app` starts and serves OpenAPI docs + `/ws/stream`

### Phase 4: Frontend Web App (`frontend/`)
- [ ] Task 13: Scaffold Next.js (App Router, TypeScript, Tailwind CSS) app and typed API/WebSocket client
- [ ] Task 14: Build `RunControls`, `TelemetryChart`, and interactive `CausalGraphView` components
- [ ] Task 15: Build `WhatIfLab`, `RecoursePanel`, and wire full Command Center in `frontend/src/app/page.tsx`

### Checkpoint: Full-Stack Complete
- [ ] `cd frontend && npm run lint && npx tsc --noEmit && npm run build` succeeds
- [ ] Live full-stack smoke test (FastAPI + Next.js) verified end-to-end

## Risks and Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| `tigramite` / `dowhy` / `torch` C-extension wheels unavailable on Python 3.14.3 | Medium | Keep external libraries as optional extras/adapters; implement deterministic NumPy/SciPy/NetworkX baseline first so the full stack always runs. |
| Frontend-backend schema drift during rapid iteration | Medium | Define Pydantic v2 schemas in `backend/schemas.py` first and mirror exact TypeScript interfaces in `frontend/src/lib/api.ts`. |
| Slow Monte Carlo rollouts degrading interactive slider UX | Low | Vectorize SCM rollouts with NumPy and cap default interactive `n_rollouts=100`, `horizon_steps=30` (< 100ms per request). |
| WebSocket disconnection or CORS errors in local dev | Low | Configure explicit CORS for `http://localhost:3000` in `backend/main.py` and auto-reconnect/fallback to REST polling in `frontend/src/lib/api.ts`. |

## Open Questions
- Confirm whether v1 should keep `tigramite`/`dowhy`/`torch` as optional extras if Python 3.14 wheels are missing.
- Confirm whether `main_demo.py` writes to root `visualizations/` (per `README.md`) while leaving `RESEARCH/visualizations/` untouched.
