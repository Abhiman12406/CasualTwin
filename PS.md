Problem Statement
Most AI systems are excellent at predicting what will happen, but significantly weaker at determining why it happened.

In complex environments such as manufacturing, cloud infrastructure, energy systems, logistics, and enterprise operations, dozens of variables can change simultaneously. A conventional ML model may identify that a failure is likely, but it cannot reliably distinguish between:

“Sensor X is correlated with the failure”
and

“Changing Sensor X would actually prevent the failure.”
Challenge
Build a Causal Digital Twin AI system capable of continuously constructing and updating a causal representation of a dynamic system.

The system should:

Ingest heterogeneous time-series and event data.
Discover potential causal relationships.
Separate correlation from intervention-based causality.
Simulate “what-if” interventions.
Predict the downstream effect of an intervention.
Recommend the smallest intervention capable of preventing or mitigating the detected failure.
Example
Instead of:
“Machine temperature indicates 82% failure probability.”

The system should attempt:
“Reducing parameter X by 7% is predicted to reduce failure probability by Y%, while changing parameter Z produces negligible improvement.”

Expected Output
Working causal AI engine
Dynamic causal graph
What-if simulator
Intervention recommendation engine
Confidence/explanation layer
Demonstration using simulated or real dataset