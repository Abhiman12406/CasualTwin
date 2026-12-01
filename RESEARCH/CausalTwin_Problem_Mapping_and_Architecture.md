# CausalTwin: Problem Statement Alignment & Architecture Mapping

This document provides a 1-to-1 mapping demonstrating how the research, algorithms, and system design align with every requirement, capability, and expected deliverable of the **CausalTwin** problem statement.

---

## 1. Requirements-to-Architecture Mapping Matrix

| Problem Statement Requirement | Research Solution & Technical Mechanism | Technology / Library |
| :--- | :--- | :--- |
| **1. Ingest heterogeneous time-series and event data** | **Dual-Stream Temporal Ingestion Pipeline**: Ingests continuous telemetry (vibration, temperature, RPM at high Hz) alongside asynchronous point events (firmware pushes, valve trips, error logs) via Neural Jump-ODEs / Marked Temporal Point Processes (MTPP). | Apache Kafka + DuckDB + PyTorch (Neural Jump-ODEs) |
| **2. Discover potential causal relationships** | **Constraint & Score-Based Dynamic Discovery**: Discovers both instantaneous and time-lagged edges ($X_{t-k} \to Y_t$) while enforcing physical topology and conservation priors. | **DYNOTEARS** + **PCMCI+** (via `tigramite` & `causalnex`) |
| **3. Separate correlation from intervention causality** | **Pearl's Structural Causal Models (SCM) & $do$-calculus**: Decouples observation $P(Y \mid X)$ from intervention $P(Y \mid \text{do}(X))$. Identifies whether $X$ is a causal ancestor of Failure $Y$ or merely a co-affected downstream symptom. | **DoWhy / PyWhy-GCM** (Graphical Causal Models) |
| **4. Simulate “what-if” interventions** | **Counterfactual Abduction-Action-Prediction Sandbox**: Performs structural abduction of exogenous noise terms $U(t)$, applies the intervention $\text{do}(X = x)$, and propagates changes through downstream structural equations. | Custom SCM Sandbox built on `dowhy.gcm` |
| **5. Predict downstream effect of intervention** | **Topological Forward Propagation**: Predicts secondary impacts across child nodes (ensures adjusting $X$ does not push downstream pressure or current past safety thresholds). | Directed Graph Neural Operators / Non-linear SCM propagation |
| **6. Recommend smallest intervention** | **Constrained Minimal Intervention Set (MIS) Optimizer**: Solves $\min \|\Delta X\|_1$ subject to $P(\text{Fail} \mid \text{do}(X)) < \epsilon$ and downstream safety margins $g_i(X) \ge 0$. | SciPy `SLSQP` / `Pyomo` constrained non-linear solver |

---

## 2. Alignment with the 6 Expected Outputs

### Output 1: Working Causal AI Engine
* **Technical Realization:** The engine combines **PyWhy-GCM** with an online Structural Causal Model (SCM). It fits non-linear structural mechanisms $X_i = f_i(\text{PA}_i, U_i)$ at every node, enabling both root-cause attribution and counterfactual generation.

### Output 2: Dynamic Causal Graph
* **Technical Realization:** An unrolled time-lagged DAG $G(t)$. Unlike a static DAG, it continuously recalculates edge weights and directions across sliding time windows using streaming DYNOTEARS, updating its topology when the system transitions between operating regimes (e.g., idle vs. peak load).

### Output 3: What-If Simulator
* **Technical Realization:** A digital twin sandbox where an operator can test arbitrary virtual interventions $\text{do}(X_i = v)$ without touching the physical plant. The simulator calculates the counterfactual trajectory:
  $$\text{Counterfactual: } Y_{\mathbf{X} \leftarrow \mathbf{x}}(u) = f_Y(\mathbf{x}, U_Y(u))$$

### Output 4: Intervention Recommendation Engine
* **Technical Realization:** A multi-objective optimization layer that returns actionable recommendations rather than raw risk scores. It identifies the Pareto-optimal intervention that minimizes operational disruption while maximizing failure risk reduction.

### Output 5: Confidence / Explanation Layer
* **Technical Realization:** 
  1. **Attribution Explanations:** Decomposes the failure anomaly score into exact percentage contributions per root-cause node.
  2. **Refutation Safety Checks:** Runs automated sensitivity checks (Placebo treatments, Random Common Cause confounders) to calculate the **E-value**—verifying that the recommendation is robust and not an artifact of observational bias.

### Output 6: Demonstration Using Simulated or Real Dataset
* **Technical Realization:** Tested on the **Tennessee Eastman Process (TEP)** (industrial chemical manufacturing with real closed-loop feedback and 21 standard fault scenarios) or **SWaT (Secure Water Treatment)** dataset. Both contain known physical ground-truth causal graphs, continuous sensor readings, and discrete valve/pump actuation events.

---

## 3. End-to-End Walkthrough of the Example Scenario

### Scenario Setup at $t = 120\text{s}$
* **Machine Temperature** = $92^\circ\text{C}$ (Abnormal, failure probability = 82%)
* **Sensor X (Coolant Flow Rate)** = $42\text{ L/min}$
* **Sensor Z (Exhaust Pressure)** = $3.8\text{ bar}$

```mermaid
flowchart LR
    subgraph Reality["Observed Correlation"]
        Fail["Failure Event (82%)"]
        Temp["Machine Temp (92°C)"]
        X["Sensor X"]
        Z["Sensor Z"]
        Temp -. Correlated .- Fail
        X -. Correlated .- Fail
        Z -. Correlated .- Fail
    end

    subgraph CausalTwin["CausalTwin Disentanglement"]
        direction TB
        X_causal["Sensor X (Valve/Flow)"] -->|"Direct Cause (Path Weight: -0.74)"| Temp_causal["Machine Temp"] --> Fail_causal["Failure Event"]
        Temp_causal -->|"Downstream Symptom (Path Weight: +0.68)"| Z_causal["Sensor Z (Pressure)"]
    end
```

### Pipeline Execution Steps
1. **Step 1: Graph Traversal & Attribution**
   * The causal graph reveals that **Sensor X is a parent of Temperature**, whereas **Sensor Z is a child of Temperature** (a downstream symptom caused by thermal expansion).
2. **Step 2: Virtual Intervention Simulation ($\text{do}$-calculus)**
   * Simulate $\text{do}(\Delta Z = -10\%)$: Temperature remains $92^\circ\text{C}$, failure risk remains $81.6\%$ (**Negligible improvement**).
   * Simulate $\text{do}(\Delta X = +7\%)$: Temperature drops to $78^\circ\text{C}$, failure risk drops to $18\%$ (**Significant mitigation**).
3. **Step 3: Minimal Intervention Formulation**
   * The optimizer selects $\Delta X = +7\%$ because it is the smallest magnitude change that brings failure probability below the safety threshold $\epsilon = 20\%$ without violating pump capacity bounds.
4. **Step 4: Explanation Output**
   > *"Reducing parameter X (Coolant Flow) by 7% is predicted to reduce failure probability from 82% to 18%, while changing parameter Z produces negligible improvement (<0.4%) because Z is a downstream symptom, not a causal driver."*

---

## 4. Why Existing Tools Must Be Combined (The Innovation Gap)

| Tool | What it Covers | Where it Fails Your Problem Statement Alone |
| :--- | :--- | :--- |
| **DoWhy alone** | What-if simulation, SCMs | Cannot continuously discover dynamic graphs from streaming sensor time-series; requires a static DAG. |
| **Tigramite alone** | Time-series causal discovery | Lacks an intervention optimizer and counterfactual recommendation engine. |
| **Dynatrace/Datadog alone** | Ingests metrics & traces | Cannot compute interventions $\text{do}(X=x)$; only identifies correlations and topology hops. |
| **CausalTwin (Our Blueprint)** | **Covers all 6 requirements** | Bridges dynamic discovery, SCM simulation, and constrained minimal intervention into a unified closed loop. |
