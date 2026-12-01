# CausalTwin™ Design System & Visual Specification

Grounded directly in the real Dribbble reference image at [`tasks/reference_design.png`](reference_design.png) (*PulseDock — Digital Twin Dashboard* by CraftedDots, captured from Dribbble).

## 1. Layout Architecture (App Shell)
- **Left Sidebar (`240px` fixed, `#0D121C`):**
  - Top Brand Lockup: Hexagon/node icon + `CausalTwin` title + `CAUSAL DIGITAL TWIN` uppercase tracked subtitle (`10px`, `#64748B`).
  - Vertical Nav List: Pill-shaped items (`rounded-xl`), active item has a subtle slate gradient fill (`linear-gradient(90deg, rgba(56, 189, 248, 0.14), rgba(15, 23, 42, 0.2))`) with a crisp `3px` left cyan accent bar (`#38BDF8`).
    - Views: `Causal Overview`, `Dynamic DAG`, `What-If Lab`, `Telemetry Stream`, `Minimal Recourse`, `Refutation Audit`.
  - Bottom Status Card (`bg-[#121826] border border-white/10 rounded-xl p-3.5`):
    - Uppercase micro-label `SYSTEM STATUS` (`10px`, `#64748B`)
    - Glowing emerald dot (`#10B981`) + `All Systems Operational` / `Hazard Detected` status text.
- **Top Header Bar (`64px` height):**
  - Left: Search / Scenario Command Input (`bg-[#131926] border border-white/10 rounded-xl`, e.g., `"Search nodes, variables, or scenarios..."`).
  - Right: Compact icon/pill cluster:
    - Scenario / Seed selector pill (`bg-[#131926] border border-white/10 rounded-xl`)
    - `● LIVE` emerald status pill (`bg-emerald-500/10 text-emerald-400 border border-emerald-500/20`)
    - Primary action button (`Run Discovery` in `#0EA5E9` / `#38BDF8` accent)

## 2. Color Palette & Surfaces (Extracted from `reference_design.png`)
- **App Shell Background:** `#0A0E17` (Deep Midnight Navy)
- **Sidebar Surface:** `#0D121C` with `1px solid rgba(255, 255, 255, 0.06)` right border
- **Card Surface:** `#101622` with `1px solid rgba(255, 255, 255, 0.07)` border and `16px` (`rounded-2xl`) radius
- **Node-Graph Canvas:** `#0B101B` with subtle `32px` grid lines (`rgba(255, 255, 255, 0.03)`)
- **Node & Semantic Accents (Concentric Halo Rings):**
  - **Controllable Actuator (`Actuator_X`):** Cyan `#38BDF8` (concentric glowing rings: `r=8`, `r=18`, `r=28` at `0.9`, `0.35`, `0.15` opacity)
  - **System State (`Machine_Temp`):** Emerald `#10B981`
  - **Failure / Hazard (`Failure_Risk`):** Coral/Rose `#F43F5E`
  - **Downstream Symptom (`Symptom_Z`):** Amber `#F59E0B`
  - **Latent / Context / Event:** Violet `#8B5CF6`
- **Text Hierarchy:**
  - Primary: `#F1F5F9`
  - Secondary / Labels: `#94A3B8`
  - Muted Uppercase Micro-labels (`10px–11px`, `tracking-wider`): `#64748B`

## 3. Main Content Hierarchy (Matching `reference_design.png`)
1. **Hero Panel — Dynamic Causal DAG (`LIVE CAUSAL GRAPH`):**
   - Full-width rounded card (`rounded-2xl`) with uppercase eyebrow `LIVE CAUSAL GRAPH` and title `Dynamic Causal Topology`.
   - Interactive SVG node-graph with concentric glowing node halos, crisp directional edges (`stroke-width: 1.5`, subtle cyan/slate opacity), and hover/click selection.
   - Bottom-left legend dots matching the 4–5 node categories (`Actuator`, `State`, `Symptom`, `Failure`, `Event`).
2. **4-Column KPI Strip (directly below Hero Graph):**
   - Each card (`bg-[#101622] border border-white/[0.07] rounded-2xl p-5`) has:
     - Top-left uppercase micro-label (`FAILURE HAZARD`, `ROOT CAUSE EFFECT`, `SYMPTOM EFFECT`, `E-VALUE CONFIDENCE`)
     - Top-right rounded-xl icon badge (`w-9 h-9`) tinted to the card's semantic color
     - Large tabular numeric metric (`28px–32px`, `font-semibold`, `#F1F5F9`)
     - Delta pill (`↑` / `↓` in emerald/rose) + comparison caption (`vs baseline`)
     - Bottom `3px` progress/magnitude bar (`rounded-full`) in the card's semantic accent color.
3. **Bottom Split Row (2-Column Grid):**
   - **Left Card:** `What-If Intervention Lab` (eyebrow `COUNTERFACTUAL SIMULATION`, header pill showing active `do(X = delta%)`, interactive slider + Monte Carlo rollout chart with shaded `p05`–`p95` confidence band and `20%` safety threshold).
   - **Right Card:** `Telemetry & Minimal Recourse` (eyebrow `REAL-TIME PULSE & RECOURSE`, synchronized telemetry/Hawkes event chart + minimal actionable recourse & placebo/E-value falsification summary).
