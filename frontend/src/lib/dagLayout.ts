import type { CausalGraphResponse, GraphEdgeSchema, GraphNodeSchema } from "@/lib/api";

export type VisualRole = "actuator" | "state" | "symptom" | "failure" | "event";

export interface PositionedNode {
  node: GraphNodeSchema;
  visualRole: VisualRole;
  x: number;
  y: number;
  col: number;
  subCol: number;
}

export interface TierHeader {
  col: number;
  x: number;
  label: string;
}

export const TIER_LABELS: Record<number, string> = {
  0: "Tier 0 · Actuators",
  1: "Tier 1 · System States",
  2: "Tier 2 · Symptoms",
  3: "Tier 3 · Hazard",
};

/** Resolve visual color/badge category for a causal graph node. */
export function resolveVisualRole(node: GraphNodeSchema): VisualRole {
  if (node.id.startsWith("event_") || node.role === "event") return "event";
  if (node.role === "failure") return "failure";
  if (node.role === "symptom") return "symptom";
  if (node.role === "actuator" || node.controllable) return "actuator";
  return "state";
}

/**
 * Select either the full graph or a focused causal subgraph (<= 10 nodes)
 * centered around `target_var` and `selectedVariable` for readable rendering.
 */
export function selectDisplaySubgraph(
  graph: CausalGraphResponse,
  selectedVariable: string,
  showAll: boolean,
): { nodes: GraphNodeSchema[]; edges: GraphEdgeSchema[]; isFiltered: boolean } {
  if (showAll || graph.nodes.length <= 16) {
    return { nodes: graph.nodes, edges: graph.edges, isFiltered: false };
  }

  const keep = new Set<string>([graph.target_var]);
  if (selectedVariable) keep.add(selectedVariable);

  const sortedEdges = [...graph.edges].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  const connectedIds = new Set<string>();
  for (const edge of sortedEdges) {
    connectedIds.add(edge.source);
    connectedIds.add(edge.target);
    if (edge.target === graph.target_var || edge.source === graph.target_var) {
      keep.add(edge.source);
      keep.add(edge.target);
    }
  }
  for (const edge of sortedEdges) {
    if (keep.has(edge.target) && keep.size < 10) {
      keep.add(edge.source);
    }
  }
  const ranked = [...graph.nodes].sort((a, b) => {
    const connA = connectedIds.has(a.id) ? 20 : 0;
    const connB = connectedIds.has(b.id) ? 20 : 0;
    const scoreA =
      connA +
      (a.controllable ? 5 : 0) +
      Math.abs(a.interventional_risk_reduction) * 10 +
      Math.abs(a.observational_correlation);
    const scoreB =
      connB +
      (b.controllable ? 5 : 0) +
      Math.abs(b.interventional_risk_reduction) * 10 +
      Math.abs(b.observational_correlation);
    return scoreB - scoreA;
  });
  for (const n of ranked) {
    if (keep.size >= 10) break;
    keep.add(n.id);
  }

  const nodes = graph.nodes.filter((n) => keep.has(n.id));
  const edges = graph.edges.filter((e) => keep.has(e.source) && keep.has(e.target));
  return { nodes, edges, isFiltered: nodes.length < graph.nodes.length };
}

/**
 * Assign 2D SVG coordinates across active causal tiers (0..3) and return
 * dynamic column x-positions so tier watermarks align with populated columns.
 */
export function layoutNodes(
  nodes: GraphNodeSchema[],
  targetVar: string,
): {
  positioned: PositionedNode[];
  colPositions: Map<number, number>;
  tierHeaders: TierHeader[];
  svgWidth: number;
  svgHeight: number;
} {
  const colForNode = (n: GraphNodeSchema): number => {
    if (n.id === targetVar || n.role === "failure") return 3;
    if (n.role === "symptom" || n.tier === 2) return 2;
    if (n.role === "actuator" || n.tier === 0) return 0;
    return 1;
  };

  const buckets = new Map<number, GraphNodeSchema[]>([
    [0, []],
    [1, []],
    [2, []],
    [3, []],
  ]);

  for (const node of nodes) {
    const col = colForNode(node);
    buckets.get(col)?.push(node);
  }

  const hasTwoColSplit = Array.from(buckets.values()).some((g) => g.length > 5);
  const width = hasTwoColSplit || nodes.length > 16 ? 1420 : 960;
  const xPad = hasTwoColSplit ? 145 : 120;
  const yPad = hasTwoColSplit ? 84 : 68;
  const rowPitch = hasTwoColSplit ? 104 : 86;
  const subColOffset = hasTwoColSplit ? 74 : 48;

  const maxPerCol = Math.max(1, ...Array.from(buckets.values()).map((g) => g.length));
  const rowsPerSubCol = maxPerCol > 5 ? Math.ceil(maxPerCol / 2) : maxPerCol;
  const height = Math.max(390, yPad * 2 + (rowsPerSubCol - 1) * rowPitch);

  const activeCols = [0, 1, 2, 3].filter((c) => (buckets.get(c)?.length ?? 0) > 0);
  const colPositions = new Map<number, number>();
  activeCols.forEach((col, idx) => {
    if (activeCols.length === 1) {
      colPositions.set(col, width / 2);
    } else {
      const frac = idx / (activeCols.length - 1);
      colPositions.set(col, xPad + frac * (width - 2 * xPad));
    }
  });

  const tierHeaders: TierHeader[] = activeCols.map((col) => ({
    col,
    x: colPositions.get(col) ?? width / 2,
    label: TIER_LABELS[col] ?? `Tier ${col}`,
  }));

  const positioned: PositionedNode[] = [];
  for (const col of activeCols) {
    const group = [...(buckets.get(col) ?? [])].sort((a, b) =>
      a.id.localeCompare(b.id, undefined, { numeric: true, sensitivity: "base" }),
    );
    const baseX = colPositions.get(col) ?? width / 2;
    const usableH = height - 2 * yPad;
    const splitTwoCols = group.length > 5;

    group.forEach((node, idx) => {
      let xOffset = 0;
      let yFrac = 0.5;
      let subCol = 0;
      if (splitTwoCols) {
        subCol = idx % 2;
        const rowIdx = Math.floor(idx / 2);
        const totalRows = Math.ceil(group.length / 2);
        xOffset = subCol === 0 ? -subColOffset : subColOffset;
        yFrac = totalRows === 1 ? 0.5 : rowIdx / (totalRows - 1);
      } else {
        yFrac = group.length === 1 ? 0.5 : idx / (group.length - 1);
        xOffset =
          group.length > 2
            ? (idx % 2 === 0 ? -1 : 1) * 24
            : group.length === 2 && col < 3
              ? idx === 0
                ? -16
                : 16
              : 0;
      }
      const y = group.length === 1 ? height / 2 : yPad + yFrac * usableH;
      positioned.push({
        node,
        visualRole: resolveVisualRole(node),
        x: Math.max(85, Math.min(width - 85, baseX + xOffset)),
        y,
        col,
        subCol,
      });
    });
  }

  return { positioned, colPositions, tierHeaders, svgWidth: width, svgHeight: height };
}
