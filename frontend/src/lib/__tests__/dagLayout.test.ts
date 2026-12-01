import { describe, expect, it } from "vitest";
import { layoutNodes, selectDisplaySubgraph } from "@/lib/dagLayout";
import type { CausalGraphResponse, GraphNodeSchema } from "@/lib/api";

function makeNode(
  id: string,
  role: string,
  tier: number,
  controllable = false,
): GraphNodeSchema {
  return {
    id,
    role,
    controllable,
    tier,
    unit: "u",
    bounds: null,
    observational_correlation: 0.4,
    interventional_risk_reduction: controllable ? 0.3 : 0,
  };
}

describe("dagLayout", () => {
  it("aligns tierHeaders strictly with populated colPositions", () => {
    const nodes = [
      makeNode("Actuator_X", "actuator", 0, true),
      makeNode("Failure_Risk", "failure", 3, false),
    ];

    const { positioned, colPositions, tierHeaders } = layoutNodes(nodes, "Failure_Risk");

    expect(tierHeaders.map((h) => h.col)).toEqual([0, 3]);
    expect(tierHeaders[0]).toEqual({
      col: 0,
      x: colPositions.get(0),
      label: "Tier 0 · Actuators",
    });
    expect(tierHeaders[1]).toEqual({
      col: 3,
      x: colPositions.get(3),
      label: "Tier 3 · Hazard",
    });
    expect(positioned.find((p) => p.node.id === "Actuator_X")?.x).toBe(colPositions.get(0));
    expect(positioned.find((p) => p.node.id === "Failure_Risk")?.x).toBe(colPositions.get(3));
  });

  it("focuses large graphs (>16 nodes) around target and selected variable", () => {
    const nodes: GraphNodeSchema[] = [
      makeNode("Actuator_0", "actuator", 0, true),
      makeNode("Failure_Risk", "failure", 3, false),
    ];
    for (let i = 1; i <= 18; i += 1) {
      nodes.push(makeNode(`Sensor_${i}`, "state", 1, false));
    }

    const graph: CausalGraphResponse = {
      graph_id: "g-large",
      run_id: "run-large",
      method_used: "native",
      target_var: "Failure_Risk",
      is_dag: true,
      created_at: "2026-12-01T00:00:00Z",
      nodes,
      edges: [
        {
          source: "Actuator_0",
          target: "Failure_Risk",
          lag: 1,
          weight: 0.8,
          p_value: 0.001,
          score: 0.8,
        },
      ],
      correlation_vs_intervention: [],
    };

    const focused = selectDisplaySubgraph(graph, "Sensor_7", false);
    expect(focused.isFiltered).toBe(true);
    expect(focused.nodes.length).toBeLessThanOrEqual(10);
    expect(focused.nodes.some((n) => n.id === "Failure_Risk")).toBe(true);
    expect(focused.nodes.some((n) => n.id === "Sensor_7")).toBe(true);

    const full = selectDisplaySubgraph(graph, "Sensor_7", true);
    expect(full.isFiltered).toBe(false);
    expect(full.nodes).toHaveLength(20);
  });

  it("expands canvas width, sorts naturally, and spaces dense multi-tier graphs", () => {
    const nodes: GraphNodeSchema[] = [
      makeNode("Failure_Risk", "failure", 3, false),
    ];
    for (let i = 1; i <= 12; i += 1) {
      nodes.push(makeNode(`XMV_${i}`, "actuator", 0, true));
    }
    for (let i = 1; i <= 22; i += 1) {
      nodes.push(makeNode(`XMEAS_${i}`, "state", 1, false));
    }
    for (let i = 23; i <= 41; i += 1) {
      nodes.push(makeNode(`XMEAS_${i}`, "symptom", 2, false));
    }

    const { positioned, svgWidth, svgHeight } = layoutNodes(nodes, "Failure_Risk");
    expect(svgWidth).toBe(1420);
    expect(svgHeight).toBeGreaterThan(1000);

    const xmeas1 = positioned.find((p) => p.node.id === "XMEAS_1")!;
    const xmeas2 = positioned.find((p) => p.node.id === "XMEAS_2")!;
    const xmeas3 = positioned.find((p) => p.node.id === "XMEAS_3")!;
    expect(xmeas1.subCol).toBe(0);
    expect(xmeas2.subCol).toBe(1);
    expect(xmeas2.x - xmeas1.x).toBeGreaterThanOrEqual(140);
    expect(xmeas3.y - xmeas1.y).toBeGreaterThanOrEqual(100);
  });
});
