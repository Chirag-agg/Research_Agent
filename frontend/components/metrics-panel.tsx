"use client"

import { Card, CardContent } from "@/components/ui/card"
import { cn } from "@/lib/utils"
import type { MetricsPanelProps } from "@/types/research"
import {
  HoverCard,
  HoverCardContent,
  HoverCardTrigger,
} from "@/components/ui/hover-card"

function colorForPct(pct: number): string {
  if (pct >= 75) return "text-[#1A7F4B]"
  if (pct >= 50) return "text-[#D97706]"
  return "text-[#C0392B]"
}

function colorForScore(score: number): string {
  return colorForPct(score * 100)
}

function formatDuration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`
  const m = Math.floor(seconds / 60)
  const s = Math.round(seconds % 60)
  return `${m}m ${s}s`
}

export function MetricsPanel({ metrics, isDeveloperMode }: MetricsPanelProps) {
  return (
    <div className="space-y-4">
      {/* Standard 2×2 grid */}
      <div className="grid grid-cols-2 gap-3">
        {/* Rigor Level */}
        <Card className="bg-zinc-900/40 border-zinc-800">
          <CardContent className="p-4">
            <p className="text-[11px] uppercase tracking-wide text-zinc-500 mb-1">
              Rigor Level
            </p>
            <p className="text-xl font-bold text-[#1E3A5F]">
              {metrics.rigor_level}
            </p>
            <p className="text-xs text-zinc-500 mt-1">
              {metrics.task_nodes} nodes · {metrics.graph_depth} depth levels
            </p>
          </CardContent>
        </Card>

        {/* Reliability Coverage */}
        <Card className="bg-zinc-900/40 border-zinc-800">
          <CardContent className="p-4">
            <p className="text-[11px] uppercase tracking-wide text-zinc-500 mb-1">
              Reliability Coverage
            </p>
            <p
              className={cn(
                "text-xl font-bold",
                colorForPct(metrics.reliability_coverage_pct)
              )}
            >
              {metrics.reliability_coverage_pct}%
            </p>
            <p className="text-xs text-zinc-500 mt-1">
              of sources independently verified
            </p>
          </CardContent>
        </Card>

        {/* Engineering Rigor Score */}
        <HoverCard openDelay={200}>
          <HoverCardTrigger asChild>
            <Card className="bg-zinc-900/40 border-zinc-800 cursor-default">
              <CardContent className="p-4">
                <p className="text-[11px] uppercase tracking-wide text-zinc-500 mb-1">
                  Research Integrity Score
                </p>
                <p
                  className={cn(
                    "text-xl font-bold",
                    colorForScore(metrics.engineering_rigor_score)
                  )}
                >
                  {metrics.engineering_rigor_score.toFixed(2)}
                </p>
                <p className="text-xs text-zinc-500 mt-1">
                  weighted quality score
                </p>
              </CardContent>
            </Card>
          </HoverCardTrigger>
          <HoverCardContent
            side="top"
            className="bg-zinc-900 border-zinc-700 text-zinc-300 text-xs w-64"
          >
            Weighted score combining source confidence (40%), methodology quality
            (40%), and domain independence (20%).
          </HoverCardContent>
        </HoverCard>

        {/* Duration */}
        <Card className="bg-zinc-900/40 border-zinc-800">
          <CardContent className="p-4">
            <p className="text-[11px] uppercase tracking-wide text-zinc-500 mb-1">
              Research Duration
            </p>
            <p className="text-xl font-bold text-zinc-300">
              {formatDuration(metrics.total_duration_seconds)}
            </p>
            <p className="text-xs text-zinc-500 mt-1">
              {metrics.parallel_agents_used} agents ran in parallel
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Developer-only section */}
      {isDeveloperMode && (
        <Card className="bg-zinc-950 border-zinc-800">
          <CardContent className="p-4 space-y-3">
            <p className="text-xs font-semibold text-zinc-400 uppercase tracking-wider">
              Technical Details
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
              <div>
                <span className="text-zinc-500">Model Routing:</span>{" "}
                <span className="text-zinc-300">
                  {metrics.model_routing_summary && typeof metrics.model_routing_summary === "object"
                    ? Object.entries(metrics.model_routing_summary).map(([k, v]) => `${k}: ${v}`).join(", ")
                    : String(metrics.model_routing_summary || "N/A")}
                </span>
              </div>
              <div>
                <span className="text-zinc-500">Reflexion Iterations:</span>{" "}
                <span className="text-zinc-300">
                  {metrics.reflexion_iterations} quality re-plan loops
                </span>
              </div>
              <div>
                <span className="text-zinc-500">Output Mode Used:</span>{" "}
                <span className="text-zinc-300 capitalize">
                  {metrics.output_mode_used}
                </span>
              </div>
              <div>
                <span className="text-zinc-500">Task Graph:</span>{" "}
                <span className="text-zinc-300">
                  {metrics.task_nodes} nodes, {metrics.graph_depth} max depth
                </span>
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
