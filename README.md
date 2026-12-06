# CausalTwin™: Continuous Causal Digital Twin AI Engine
### Discovers Why a System Is Failing, Simulates Interventions, and Recommends Minimal Actionable Recourse

---

## 📌 Overview
Most AI and predictive maintenance systems operate on Pearl's Level 1 (Association / Observation: $P(Y \mid X)$). They identify that a failure is likely, but confuse high-correlation downstream symptoms (e.g. vibration sensor $Z$, alert count) with true upstream controllable root causes (e.g. valve intake $X$). Intervening on a symptom produces zero system recovery.

**CausalTwin** elevates digital twins to Pearl's Level 2 (Intervention: $P(Y \mid \text{do}(X=x))$) and Level 3 (Counterfactuals). It continuously:
1. Ingests heterogeneous continuous telemetry and asynchronous discrete event logs (via self-exciting Hawkes decay kernels).
2. Discovers dynamic time-lagged Directed Acyclic Graphs (DAGs) under domain tier constraints.
3. Calibrates Structural Causal Models (SCMs) and executes Pearl's do-calculus.
4. Simulates multi-horizon forward "what-if" trajectories under candidate interventions.
5. Prescribes Pareto-minimal actionable recourse: the smallest actuator adjustment that guarantees system safety.
6. Validates recommendations against falsification tests (placebo treatment and confounder sensitivity).

---

## 🚀 Quickstart

### Run the End-to-End Demonstration
```bash
python main_demo.py
```

This runs:
- Synthetic telemetry generation with progressive valve stiction drift causing an 83.5% failure hazard.
- Causal discovery extracting the dynamic DAG.
- Direct benchmark of Correlation vs. Interventional Risk Reduction:
  - **Actuator X**: +0.734 correlation, **+53.4% interventional risk reduction** (True Root Cause).
  - **Symptom Z**: +0.567 correlation, **0.0% interventional risk reduction** (Spurious Correlate / Symptom).
- Prescriptive minimal recourse: recommends reducing Actuator X by 32% (drops failure risk to 18.9%, safely below the 20% limit).
- What-if simulation rollouts comparing baseline trajectory vs Actuator X intervention vs Symptom Z intervention.
- Automated refutation tests (Placebo test: passed with 0.0000 false effect; Confounder sensitivity: robust score 0.852).
- Exports publication-quality PNG charts and a standalone interactive HTML dashboard.

---

## 📊 Interactive Dashboard & Visualizations
- **Interactive Dashboard**: [`visualizations/causaltwin_dashboard.html`](visualizations/causaltwin_dashboard.html) (Live Chart.js curves, interactive SVG DAG, decision tables).
- **Time-Series Telemetry**: [`visualizations/telemetry_timeseries.png`](visualizations/telemetry_timeseries.png).
- **Correlation vs. Intervention Chart**: [`visualizations/correlation_vs_intervention.png`](visualizations/correlation_vs_intervention.png).
- **What-If Rollout Trajectories**: [`visualizations/what_if_simulation_rollouts.png`](visualizations/what_if_simulation_rollouts.png).

---

## 📂 Codebase Structure
- `causaltwin/ingestion.py`: Synchronizes continuous multi-channel telemetry with discrete point-process events using decaying intensity kernels.
- `causaltwin/discovery.py`: Discovers dynamic time-lagged DAGs using partial correlation tests, autoregressive modeling, and domain background constraints.
- `causaltwin/scm.py`: Structural Causal Model implementation with Pearl's graphical surgery (`DoEngine`) enforcing Interventional Invariance.
- `causaltwin/simulator.py`: Multi-step forward horizon what-if simulator with Monte Carlo confidence envelopes.
- `causaltwin/recommender.py`: Constrained recourse optimization searching for minimal actuator changes that bring failure probability below safety thresholds.
- `causaltwin/explanation.py`: Natural-language diagnostic reasoning and falsification suite (Placebo treatment and confounder sensitivity tests).
- `causaltwin/visualizer.py`: Visual diagnostics and standalone HTML5/JS dashboard generator.
- `causaltwin/benchmark_data.py`: Synthetic cyber-physical / distributed microservice failure scenario generator with known ground-truth structural DAG.
- `main_demo.py`: Fully integrated CLI demonstration executing all pipeline phases.

---

## 📑 Research Report
For the complete research synthesis, see [`deep_research_causaltwin.md`](deep_research_causaltwin.md).

---

## ☁️ Production Deployment (Vercel + Render)

### 1. Backend on Render (`render.yaml`)
- Deploy from the repository root using [`render.yaml`](render.yaml) (service `causaltwin-api`, health check `/api/health`).
- Set environment variables in Render:
  - `CAUSALTWIN_CORS_ORIGINS`: JSON array of your Vercel domain(s), e.g. `["https://your-app.vercel.app"]`.
  - `CAUSALTWIN_CORS_ORIGIN_REGEX` *(optional)*: Regex for Vercel preview deployments, e.g. `^https://your-app-.*\.vercel\.app$`.
  - `CAUSALTWIN_SEED_DEFAULT_RUN`: `true` (seeds `demo-valve-stiction` on startup when the database is empty).

### 2. Frontend on Vercel (`frontend/`)
- Import the repository in Vercel and set **Root Directory** to `frontend`.
- Set environment variables in Vercel:
  - `NEXT_PUBLIC_API_BASE_URL`: Your Render backend URL, e.g. `https://causaltwin-api.onrender.com`.
  - `NEXT_PUBLIC_WS_BASE_URL` *(optional)*: Derived automatically as `wss://...` from `NEXT_PUBLIC_API_BASE_URL` if omitted.
