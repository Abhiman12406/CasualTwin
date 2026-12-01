"use client";

import { useMemo, useState } from "react";
import { GitFork, Maximize2, Scissors, SlidersHorizontal, ZoomIn, ZoomOut } from "lucide-react";
import type { CausalGraphResponse, GraphEdgeSchema, GraphNodeSchema } from "@/lib/api";
import {
  layoutNodes,
  resolveVisualRole,
  selectDisplaySubgraph,
  type PositionedNode,
  type TierHeader,
  type VisualRole,
} from "@/lib/dagLayout";

interface CausalGraphViewProps {
  graph: CausalGraphResponse | null;
  selectedVariable: string;
  onSelectVariable: (variable: string) => void;
  mutilatedEdges?: [string, string][];
  searchQuery?: string;
  isLoading?: boolean;
}

const ROLE_STYLES: Record<
  VisualRole,
  { color: string; label: string }
> = {
  actuator: {
    color: "#38BDF8",
    label: "Actuator",
  },
  state: {
    color: "#4CC38A",
    label: "State",
  },
  symptom: {
    color: "#E5A00D",
    label: "Symptom",
  },
  failure: {
    color: "#E5484D",
    label: "Failure",
  },
  event: {
    color: "#A1A1A6",
    label: "Event",
  },
};

interface EdgeGeometry {
  pathD: string;
  labelX: number;
  labelY: number;
}

/**
 * Compute non-overlapping cubic Bezier geometry for directed edges.
 * Intra-tier / same-column edges bow outward into the open gutter instead of
 * cutting vertically through intermediate nodes; cross-tier edges use smooth
 * horizontal-tangent S-curves or obstacle-avoiding arcs.
 */
function computeEdgeGeometry(
  src: PositionedNode,
  dst: PositionedNode,
  positioned: PositionedNode[],
  idx: number,
  lane: number,
  svgHeight: number,
): EdgeGeometry {
  const dx = dst.x - src.x;
  const dy = dst.y - src.y;
  const rOffset = 24;

  const evalCubic = (
    p0x: number,
    p0y: number,
    p1x: number,
    p1y: number,
    p2x: number,
    p2y: number,
    p3x: number,
    p3y: number,
    t: number,
  ) => {
    const mt = 1 - t;
    return {
      x: mt * mt * mt * p0x + 3 * mt * mt * t * p1x + 3 * mt * t * t * p2x + t * t * t * p3x,
      y: mt * mt * mt * p0y + 3 * mt * mt * t * p1y + 3 * mt * t * t * p2y + t * t * t * p3y,
    };
  };

  let cp1x: number;
  let cp1y: number;
  let cp2x: number;
  let cp2y: number;

  const isSameSubCol = Math.abs(dx) < 30;
  const isSameTier = src.col === dst.col;

  if (isSameSubCol || (isSameTier && Math.abs(dy) > 95)) {
    // Route intra-tier edges outward into the gutter so they never cut through nodes
    const dir = isSameSubCol ? (src.subCol === 0 ? -1 : 1) : dx >= 0 ? 1 : -1;
    const bow = 54 + Math.min(95, Math.abs(dy) * 0.16) + (lane % 4) * 16;
    cp1x = src.x + dir * bow;
    cp1y = src.y + dy * 0.25;
    cp2x = dst.x + dir * bow;
    cp2y = dst.y - dy * 0.25;
  } else {
    const crossesOtherNode = positioned.some((other) => {
      if (other.node.id === src.node.id || other.node.id === dst.node.id) return false;
      const minX = Math.min(src.x, dst.x) + 22;
      const maxX = Math.max(src.x, dst.x) - 22;
      if (other.x < minX || other.x > maxX) return false;
      const tProj = (other.x - src.x) / (dx || 1);
      const expectedY = src.y + tProj * dy;
      return Math.abs(other.y - expectedY) < 48;
    });

    if (crossesOtherNode) {
      const arcDir = src.y <= Math.min(180, svgHeight * 0.28) ? 1 : -1;
      const arcMag = 105 + (lane % 3) * 20;
      const midX = (src.x + dst.x) / 2;
      const midY = (src.y + dst.y) / 2 + arcDir * arcMag;
      cp1x = (src.x + midX) / 2;
      cp1y = midY;
      cp2x = (dst.x + midX) / 2;
      cp2y = midY;
    } else {
      const tangentX = Math.max(42, Math.abs(dx) * 0.42);
      const sign = dx >= 0 ? 1 : -1;
      const laneSpread = ((lane % 5) - 2) * 8 + (Math.abs(dy) < 8 ? -16 : 0);
      cp1x = src.x + sign * tangentX;
      cp1y = src.y + laneSpread;
      cp2x = dst.x - sign * tangentX;
      cp2y = dst.y + laneSpread;
    }
  }

  const d1 = Math.max(1, Math.hypot(cp1x - src.x, cp1y - src.y));
  const d2 = Math.max(1, Math.hypot(dst.x - cp2x, dst.y - cp2y));
  const startX = src.x + ((cp1x - src.x) / d1) * rOffset;
  const startY = src.y + ((cp1y - src.y) / d1) * rOffset;
  const endX = dst.x - ((dst.x - cp2x) / d2) * (rOffset + 4);
  const endY = dst.y - ((dst.y - cp2y) / d2) * (rOffset + 4);

  const labelT = idx % 2 === 0 ? 0.44 : 0.56;
  const labelPt = evalCubic(startX, startY, cp1x, cp1y, cp2x, cp2y, endX, endY, labelT);

  return {
    pathD: `M ${startX.toFixed(1)} ${startY.toFixed(1)} C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${endX.toFixed(1)} ${endY.toFixed(1)}`,
    labelX: labelPt.x,
    labelY: labelPt.y,
  };
}

export function CausalGraphView({
  graph,
  selectedVariable,
  onSelectVariable,
  mutilatedEdges = [],
  searchQuery = "",
  isLoading = false,
}: CausalGraphViewProps) {
  const [showAllNodes, setShowAllNodes] = useState(false);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [hoveredEdgeKey, setHoveredEdgeKey] = useState<string | null>(null);
  const [zoomMode, setZoomMode] = useState<"auto" | "fit" | number>("auto");

  const { displayNodes, displayEdges, positioned, posMap, tierHeaders, svgWidth, svgHeight } =
    useMemo(() => {
      if (!graph) {
        return {
          displayNodes: [] as GraphNodeSchema[],
          displayEdges: [] as GraphEdgeSchema[],
          positioned: [] as PositionedNode[],
          posMap: new Map<string, PositionedNode>(),
          tierHeaders: [] as TierHeader[],
          svgWidth: 960,
          svgHeight: 390,
        };
      }
      const sub = selectDisplaySubgraph(graph, selectedVariable, showAllNodes);
      const {
        positioned: pos,
        tierHeaders: headers,
        svgWidth: w,
        svgHeight: h,
      } = layoutNodes(sub.nodes, graph.target_var);
      const map = new Map<string, PositionedNode>(pos.map((p) => [p.node.id, p]));
      return {
        displayNodes: sub.nodes,
        displayEdges: sub.edges,
        positioned: pos,
        posMap: map,
        tierHeaders: headers,
        svgWidth: w,
        svgHeight: h,
      };
    }, [graph, selectedVariable, showAllNodes]);

  const mutilatedSet = useMemo(() => {
    const s = new Set<string>();
    for (const [u, v] of mutilatedEdges) {
      s.add(`${u}->${v}`);
    }
    return s;
  }, [mutilatedEdges]);

  const activeNode = useMemo(() => {
    const targetId = hoveredNodeId || selectedVariable;
    return graph?.nodes.find((n) => n.id === targetId) ?? null;
  }, [graph, hoveredNodeId, selectedVariable]);

  const focusNodeId = hoveredNodeId || (displayNodes.length > 12 ? selectedVariable : null);

  const { activeNeighbors, focusEdgeCount } = useMemo(() => {
    if (!focusNodeId) {
      return { activeNeighbors: null as Set<string> | null, focusEdgeCount: 0 };
    }
    const neighbors = new Set<string>([focusNodeId]);
    let count = 0;
    for (const edge of displayEdges) {
      if (edge.source === focusNodeId || edge.target === focusNodeId) {
        neighbors.add(edge.source);
        neighbors.add(edge.target);
        count += 1;
      }
    }
    return { activeNeighbors: neighbors, focusEdgeCount: count };
  }, [focusNodeId, displayEdges]);

  const computedEdges = useMemo(() => {
    const sourceLaneCount = new Map<string, number>();
    return displayEdges
      .map((edge, idx) => {
        const src = posMap.get(edge.source);
        const dst = posMap.get(edge.target);
        if (!src || !dst) return null;

        const laneKey = `${src.col}:${src.subCol}->${dst.col}:${dst.subCol}`;
        const lane = sourceLaneCount.get(laneKey) ?? 0;
        sourceLaneCount.set(laneKey, lane + 1);

        const edgeKey = `${edge.source}->${edge.target}`;
        const isMutilated = mutilatedSet.has(edgeKey);
        const isConnectedToFocus = focusNodeId
          ? edge.source === focusNodeId || edge.target === focusNodeId
          : edge.source === selectedVariable || edge.target === selectedVariable;
        const isHovered = hoveredEdgeKey === edgeKey;
        const isHighlighted = isMutilated || isConnectedToFocus || isHovered;
        const geom = computeEdgeGeometry(src, dst, positioned, idx, lane, svgHeight);

        return {
          edge,
          edgeKey,
          isMutilated,
          isConnectedToFocus,
          isHovered,
          isHighlighted,
          geom,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null);
  }, [displayEdges, posMap, positioned, svgHeight, mutilatedSet, focusNodeId, selectedVariable, hoveredEdgeKey]);

  const isLargeCanvas = svgWidth > 960 || svgHeight > 450;
  const effectiveZoom: "fit" | number =
    zoomMode === "auto" ? (isLargeCanvas ? 1 : "fit") : zoomMode;

  const normalizedQuery = searchQuery.trim().toLowerCase();

  return (
    <section
      aria-label="Dynamic Causal Topology"
      className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] overflow-hidden"
    >
      {/* Card Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-4 border-b border-[#EDEDED]/[0.08]">
        <div className="flex items-center gap-3">
          <h2 className="text-base font-medium text-[#EDEDED]">
            Dynamic Causal Topology
          </h2>
          {graph && (
            <span className="text-xs font-mono text-[#4CC38A]">
              {graph.is_dag ? "Strict DAG" : "Graph"}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {graph && isLargeCanvas && (
            <div className="inline-flex h-8 items-center rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] overflow-hidden text-xs text-[#A1A1A6]">
              <button
                type="button"
                aria-label="Zoom out graph"
                onClick={() =>
                  setZoomMode((prev) => {
                    const cur = prev === "auto" || prev === "fit" ? 1 : prev;
                    return Math.max(0.55, Number((cur - 0.15).toFixed(2)));
                  })
                }
                className="h-full px-2 hover:text-[#EDEDED] hover:bg-[#2C2C2F] transition-colors cursor-pointer"
              >
                <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
              <button
                type="button"
                aria-label="Fit graph to container"
                onClick={() => setZoomMode((prev) => (prev === "fit" ? 1 : "fit"))}
                className="h-full px-2 border-x border-[#EDEDED]/[0.08] font-mono hover:text-[#EDEDED] hover:bg-[#2C2C2F] transition-colors cursor-pointer inline-flex items-center gap-1"
              >
                <Maximize2 className="h-3 w-3" strokeWidth={1.5} />
                <span>{effectiveZoom === "fit" ? "Fit" : `${Math.round(effectiveZoom * 100)}%`}</span>
              </button>
              <button
                type="button"
                aria-label="Zoom in graph"
                onClick={() =>
                  setZoomMode((prev) => {
                    const cur = prev === "auto" || prev === "fit" ? 1 : prev;
                    return Math.min(1.6, Number((cur + 0.15).toFixed(2)));
                  })
                }
                className="h-full px-2 hover:text-[#EDEDED] hover:bg-[#2C2C2F] transition-colors cursor-pointer"
              >
                <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          )}
          {graph && graph.nodes.length > 16 && (
            <button
              type="button"
              onClick={() => setShowAllNodes((prev) => !prev)}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-xs text-[#A1A1A6] hover:text-[#EDEDED] transition-colors duration-150 cursor-pointer"
            >
              <SlidersHorizontal className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              <span>
                {showAllNodes
                  ? `Focused subgraph (${displayNodes.length})`
                  : `Show all ${graph.nodes.length} nodes`}
              </span>
            </button>
          )}
          {graph && (
            <div className="flex items-center gap-2 rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-3 h-8 text-xs text-[#A1A1A6] font-mono tabular-nums">
              <GitFork className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              <span>
                {displayNodes.length}/{graph.nodes.length} nodes · {displayEdges.length} edges ·{" "}
                <span className="text-[#EDEDED]">{graph.method_used}</span>
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Canvas Container */}
      <div
        className="relative bg-[#111113]"
        style={{
          backgroundImage:
            "linear-gradient(to right, rgba(237,237,237,0.03) 1px, transparent 1px), linear-gradient(to bottom, rgba(237,237,237,0.03) 1px, transparent 1px)",
          backgroundSize: "32px 32px",
        }}
      >
        {isLoading && !graph ? (
          <div className="h-[360px] flex items-center justify-center">
            <div className="text-center space-y-2">
              <div className="h-6 w-6 mx-auto rounded-full border-2 border-[#EDEDED]/20 border-t-[#38BDF8] animate-spin" />
              <p className="text-xs text-[#85858B]">Discovering time-lagged causal DAG</p>
            </div>
          </div>
        ) : !graph || positioned.length === 0 ? (
          <div className="h-[340px] flex items-center justify-center p-6 text-center">
            <div className="max-w-sm space-y-1.5">
              <p className="text-sm font-medium text-[#EDEDED]">No causal graph discovered yet</p>
              <p className="text-xs text-[#85858B]">
                Run discovery in the header to infer the time-lagged DAG and calibrate the Structural Causal Model.
              </p>
            </div>
          </div>
        ) : (
          <div className={effectiveZoom === "fit" ? "w-full" : "w-full max-h-[680px] overflow-auto"}>
            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              style={
                effectiveZoom === "fit"
                  ? undefined
                  : {
                      width: `${Math.round(svgWidth * effectiveZoom)}px`,
                      height: `${Math.round(svgHeight * effectiveZoom)}px`,
                    }
              }
              className={`select-none ${
                effectiveZoom === "fit"
                  ? `w-full ${svgHeight > 420 ? "h-[540px] sm:h-[620px]" : "h-[320px] sm:h-[380px] lg:h-[400px]"}`
                  : "block mx-auto"
              }`}
              role="img"
              aria-label={`Causal DAG with ${displayNodes.length} variables and ${displayEdges.length} directed edges`}
            >
              <defs>
                <marker
                  id="arrow-default"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="rgba(161, 161, 166, 0.7)" />
                </marker>

                <marker
                  id="arrow-dim"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="rgba(161, 161, 166, 0.28)" />
                </marker>

                <marker
                  id="arrow-active"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#38BDF8" />
                </marker>

                <marker
                  id="arrow-mutilated"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="rgba(229, 72, 77, 0.75)" />
                </marker>
              </defs>

              {/* Tier Column Guides */}
              <g className="text-[11px] font-medium" fill="rgba(133, 133, 139, 0.75)">
                {tierHeaders.map((header) => (
                  <text key={header.col} x={header.x} y="28" textAnchor="middle">
                    {header.label}
                  </text>
                ))}
              </g>

              {/* Directed Causal Edges (background first, highlighted on top) */}
              <g>
                {[...computedEdges]
                  .sort((a, b) => Number(a.isHighlighted) - Number(b.isHighlighted))
                  .map(({ edge, edgeKey, isMutilated, isConnectedToFocus, isHovered, isHighlighted, geom }) => {
                    const isDimmed = Boolean(focusNodeId) && !isHighlighted;
                    const strokeColor = isMutilated
                      ? "#E5484D"
                      : isConnectedToFocus || isHovered
                        ? "#38BDF8"
                        : "rgba(161, 161, 166, 0.45)";
                    const markerId = isMutilated
                      ? "url(#arrow-mutilated)"
                      : isConnectedToFocus || isHovered
                        ? "url(#arrow-active)"
                        : isDimmed
                          ? "url(#arrow-dim)"
                          : "url(#arrow-default)";
                    const strokeW = Math.min(2.4, 1.2 + Math.abs(edge.weight) * 1.15);
                    const strokeOpacity = isMutilated
                      ? 0.9
                      : isConnectedToFocus || isHovered
                        ? 0.95
                        : isDimmed
                          ? 0.14
                          : displayEdges.length > 20
                            ? 0.32
                            : 0.6;

                    return (
                      <g
                        key={edgeKey}
                        onMouseEnter={() => setHoveredEdgeKey(edgeKey)}
                        onMouseLeave={() => setHoveredEdgeKey(null)}
                        className="cursor-pointer"
                      >
                        {/* Invisible wider hit target for easy hovering */}
                        <path d={geom.pathD} fill="none" stroke="transparent" strokeWidth={10} />
                        <path
                          d={geom.pathD}
                          fill="none"
                          stroke={strokeColor}
                          strokeWidth={isHighlighted ? strokeW + 0.5 : isDimmed ? 1 : strokeW}
                          strokeDasharray={isMutilated ? "5 4" : undefined}
                          strokeOpacity={strokeOpacity}
                          markerEnd={markerId}
                        />
                      </g>
                    );
                  })}
              </g>

              {/* Instrument Nodes */}
              <g>
                {positioned.map(({ node, visualRole, x, y }) => {
                  const style = ROLE_STYLES[visualRole];
                  const isSelected = node.id === selectedVariable;
                  const isHovered = node.id === hoveredNodeId;
                  const matchesSearch =
                    !normalizedQuery ||
                    node.id.toLowerCase().includes(normalizedQuery) ||
                    node.role.toLowerCase().includes(normalizedQuery);
                  const isNeighbor = !activeNeighbors || activeNeighbors.has(node.id);
                  const opacity = !matchesSearch ? 0.25 : isNeighbor ? 1 : 0.45;

                return (
                  <g
                    key={node.id}
                    transform={`translate(${x.toFixed(1)}, ${y.toFixed(1)})`}
                    opacity={opacity}
                    role="button"
                    tabIndex={0}
                    aria-label={`Select node ${node.id}, role ${node.role}, ${node.controllable ? "controllable" : "read-only"}, interventional risk reduction ${(node.interventional_risk_reduction * 100).toFixed(1)} percent`}
                    aria-pressed={isSelected}
                    onClick={() => onSelectVariable(node.id)}
                    onMouseEnter={() => setHoveredNodeId(node.id)}
                    onMouseLeave={() => setHoveredNodeId(null)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectVariable(node.id);
                      }
                    }}
                    className="cursor-pointer focus:outline-none"
                  >
                    {isSelected && (
                      <circle
                        r="30"
                        fill="none"
                        stroke="#38BDF8"
                        strokeWidth="1.5"
                        strokeDasharray="4 3"
                      />
                    )}

                    {/* Outer Instrument Ring */}
                    <circle
                      r="22"
                      fill="#19191B"
                      stroke={style.color}
                      strokeWidth="1.25"
                      strokeOpacity={isSelected || isHovered ? 0.75 : 0.35}
                    />

                    {/* Inner Core */}
                    <circle
                      r="8"
                      fill={style.color}
                      fillOpacity={isSelected || isHovered ? 1 : 0.88}
                    />

                    {/* Variable Label */}
                    <text
                      y="38"
                      textAnchor="middle"
                      fontSize="12"
                      fontWeight={isSelected ? "500" : "400"}
                      fill={isSelected ? "#EDEDED" : "#A1A1A6"}
                    >
                      {node.id}
                    </text>

                    {/* Controllability / Effect Readout */}
                    <text
                      y="52"
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono), monospace"
                      fill={node.controllable ? "#38BDF8" : "#85858B"}
                    >
                      {node.controllable ? "ctrl" : visualRole} ·{" "}
                      {(node.interventional_risk_reduction * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}
            </g>

            {/* Edge Weight Badges & Mutilation Markers (rendered above nodes) */}
            <g className="pointer-events-none">
              {computedEdges.map(({ edge, edgeKey, isMutilated, isConnectedToFocus, isHovered, geom }) => {
                if (isMutilated) {
                  return (
                    <g key={`badge-${edgeKey}`} transform={`translate(${geom.labelX.toFixed(1)}, ${geom.labelY.toFixed(1)})`}>
                      <circle r="9" fill="#111113" stroke="#E5484D" strokeWidth="1.25" />
                      <path d="M -3.5 -3.5 L 3.5 3.5 M 3.5 -3.5 L -3.5 3.5" stroke="#E5484D" strokeWidth="1.5" />
                    </g>
                  );
                }
                const showBadge =
                  isHovered ||
                  displayEdges.length <= 10 ||
                  (isConnectedToFocus && focusEdgeCount <= 6);
                if (!showBadge) return null;

                return (
                  <g key={`badge-${edgeKey}`} transform={`translate(${geom.labelX.toFixed(1)}, ${(geom.labelY - 8).toFixed(1)})`}>
                    <rect
                      x="-26"
                      y="-9"
                      width="52"
                      height="18"
                      rx="4"
                      fill="#19191B"
                      fillOpacity={0.94}
                      stroke={isConnectedToFocus || isHovered ? "rgba(56,189,248,0.45)" : "rgba(237,237,237,0.12)"}
                    />
                    <text
                      x="0"
                      y="3"
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono), monospace"
                      fill={isConnectedToFocus || isHovered ? "#38BDF8" : "#A1A1A6"}
                    >
                      {edge.weight >= 0 ? "+" : ""}
                      {edge.weight.toFixed(2)}
                      {edge.lag > 0 ? ` t-${edge.lag}` : ""}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
          </div>
        )}

        {/* Bottom Legend & Active Node Inspector */}
        <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-3 border-t border-[#EDEDED]/[0.08] bg-[#141415]">
          <div className="flex flex-wrap items-center gap-4 text-xs text-[#A1A1A6]">
            {(Object.keys(ROLE_STYLES) as VisualRole[]).map((role) => (
              <div key={role} className="flex items-center gap-1.5">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: ROLE_STYLES[role].color }}
                  aria-hidden="true"
                />
                <span>{ROLE_STYLES[role].label}</span>
              </div>
            ))}
            {mutilatedEdges.length > 0 && (
              <div className="flex items-center gap-1.5 text-[#E5484D]">
                <Scissors className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
                <span>Severed by do({selectedVariable})</span>
              </div>
            )}
          </div>

          {activeNode && (
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="font-mono font-medium text-[#EDEDED]">
                {activeNode.id}
              </span>
              <span className="text-[#85858B]">
                {activeNode.controllable ? "Controllable actuator" : `${activeNode.role} (read-only)`}
              </span>
              <span className="text-[#A1A1A6] font-mono tabular-nums">
                |r|={Math.abs(activeNode.observational_correlation).toFixed(2)}
              </span>
              <span className="text-[#38BDF8] font-mono tabular-nums">
                do-ΔRisk={(activeNode.interventional_risk_reduction * 100).toFixed(1)}%
              </span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
