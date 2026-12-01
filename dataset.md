# CausalTwin: Benchmark Datasets & Simulators Reference

This document catalogs open-source datasets, physics-based simulators, and benchmarking environments available for training, validating, and demonstrating the **CausalTwin** AI system.

---

## 1. Industrial & Cyber-Physical Systems (Best for Physical Digital Twins)

### A. Tennessee Eastman Process (TEP) — *Primary Recommendation*
* **Domain:** Chemical manufacturing plant simulation created by Eastman Chemical Company and standardized by MIT/Harvard.
* **Why it fits CausalTwin:**
  * **52 Variables:** 41 continuous measurements (reactor pressure, cooling temperature, flow rates) + 12 manipulated variables (coolant valves, feed stream valves).
  * **21 Ground-Truth Fault Scenarios:** Includes cooling water failure, reaction kinetics drift, sticking valves, feed composition fluctuations, and condenser fouling.
  * **Interactive What-If Simulation:** Unlike static logs, Python wrappers enable live intervention testing ($\text{do}(X = x)$). Adjusting a valve parameter by 7% dynamically updates pressure and temperature across downstream units.
* **Repositories & Implementations:**
  * [`ccreinartz11/pytep`](https://github.com/ccreinartz11/pytep): Python simulation API facilitating interactive scenario configuration and control loop experimentation.
  * [`camaramm/tennessee-eastman-profBraatz`](https://github.com/camaramm/tennessee-eastman-profBraatz): Canonical open-loop and closed-loop data and simulation models.
  * [`lmelvix/tennessee-eastman-fault-detection`](https://github.com/lmelvix/tennessee-eastman-fault-detection): Pre-processed fault detection datasets with standard ML splits.

---

### B. Secure Water Treatment (SWaT) & WADI Testbed (iTrust, SUTD)
* **Domain:** Operational, physical 6-stage industrial water treatment plant testbed.
* **Why it fits CausalTwin:**
  * **51 Continuous Sensors & Discrete Actuators:** Flow meters, differential pressure transmitters, motorized valves, chemical dosing pumps, and water level switches.
  * **36 Documented Incident Scenarios:** Contains 11 continuous operational days under normal conditions followed by 36 multi-point cyber-physical attack and mechanical fault scenarios with documented causal propagation.
* **Preprocessing & Loader Tools:**
  * [`cbhua/swat-preprocess`](https://github.com/cbhua/swat-preprocess): Clean data pipeline and normalization utilities for SWaT CSVs.
  * Official dataset portal: [iTrust Center for Research in Cyber Security](https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/).

---

## 2. Cloud Infrastructure & Microservices (Best for IT/Enterprise Digital Twins)

### A. Coroot RCA Lab
* **Domain:** Cloud-native Kubernetes infrastructure and distributed microservices.
* **Repository:** [`coroot/rca-lab`](https://github.com/coroot/rca-lab)
* **Why it fits CausalTwin:**
  * **Heterogeneous Telemetry:** Generates OpenTelemetry metric streams (CPU, memory, connection pools, network latency), distributed trace graphs, and discrete events (container OOM kills, deployments, config changes).
  * **Live Incident Sandbox:** Reproduces real production incidents in an active cluster, allowing the what-if simulator to execute corrective actions (e.g., container restarts, bandwidth throttling, thread pool limits).

---

### B. Train-Ticket / Sock Shop with Chaos Mesh
* **Domain:** Microservice e-commerce and booking platforms (40+ containerized microservices).
* **Why it fits CausalTwin:**
  * **Fault Injection & Propagation:** By pairing with **Chaos Mesh**, specific synthetic faults can be injected into targeted nodes (e.g., introduce 200ms latency on Order-Service or drop 30% packets on Auth-DB).
  * **Causal Disentanglement:** Validates whether the causal engine can distinguish between root causes and cascading alert storms across downstream microservices.

---

## 3. Equipment Degradation & Causal Benchmarks

### A. NASA C-MAPSS (Turbofan Engine Degradation)
* **Domain:** Run-to-failure telemetry from simulated commercial turbofan engines under varying flight regimes.
* **Why it fits CausalTwin:**
  * 21 continuous sensor channels (rotor speed, bypass ratios, temperature and pressure at distinct turbine stages).
  * Suitable for testing counterfactual prognostics: *"If engine load is derated by 10% during high-altitude climb, how much does the predicted failure risk drop?"*

---

### B. CauseMe Benchmark ([causeme.uv.es](https://causeme.uv.es))
* **Domain:** Time-series causal discovery benchmark developed by climate and physical system scientists.
* **Why it fits CausalTwin:**
  * Provides synthetic and realistic multivariate time series paired with mathematically proven, ground-truth DAGs to benchmark precision/recall of the causal graph discovery engine.

---

## 4. Synthetic SCM Sandbox (For Day 1 Development & Unit Testing)

Before connecting to complex physical or cloud simulators, build a verified synthetic Structural Causal Model using **DoWhy-GCM** or **Tigramite**:

```python
import numpy as np
import networkx as nx
import dowhy.gcm as gcm

# 1. Define Ground-Truth Causal Topology
causal_graph = nx.DiGraph([
    ("Coolant_Flow_X", "Machine_Temp"),
    ("Feed_Rate", "Machine_Temp"),
    ("Machine_Temp", "Exhaust_Pressure_Z"),
    ("Machine_Temp", "Failure_Event")
])

# 2. Assign Non-linear Structural Mechanisms
causal_model = gcm.StructuralCausalModel(causal_graph)
causal_model.set_causal_mechanism("Coolant_Flow_X", gcm.ScipyDistribution(gcm.distributions.Normal(loc=50, scale=5)))
causal_model.set_causal_mechanism("Feed_Rate", gcm.ScipyDistribution(gcm.distributions.Normal(loc=100, scale=10)))
causal_model.set_causal_mechanism("Machine_Temp", gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
causal_model.set_causal_mechanism("Exhaust_Pressure_Z", gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
causal_model.set_causal_mechanism("Failure_Event", gcm.AdditiveNoiseModel(gcm.ml.create_logistic_regression()))

# 3. Simulate What-if Intervention (do-calculus)
# Compare do(Coolant_Flow_X = +7%) vs do(Exhaust_Pressure_Z = -10%)
```

---

## Recommended Staged Adoption Plan

1. **Phase 1 (Synthetic SCM Sandbox):** Verify mathematical convergence of graph discovery, counterfactual abduction, and minimal intervention optimization under 100% known ground truth.
2. **Phase 2 (Tennessee Eastman Process via `pyTEP`):** Test closed-loop feedback control, continuous time-series, and industrial fault scenario mitigations.
3. **Phase 3 (Physical/Cloud Deployment):** Validate on the **SWaT** industrial dataset or **Coroot RCA Lab** for heterogeneous metric and event log fusion.
