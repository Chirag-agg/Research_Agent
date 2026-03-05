"use client";

import React from "react";
import { cn } from "@/lib/utils";
import { AlertTriangle, Search, HelpCircle, ArrowRight } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { ResearchGapsProps } from "@/types/research";

const sectionConfig = [
  {
    key: "insufficient_evidence" as const,
    title: "Insufficient Evidence",
    icon: HelpCircle,
    emptyText: "All claims have adequate supporting evidence.",
    iconColor: "text-amber-400",
  },
  {
    key: "unresolved_contradictions" as const,
    title: "Unresolved Contradictions",
    icon: AlertTriangle,
    emptyText: "No unresolved contradictions detected.",
    iconColor: "text-orange-400",
  },
  {
    key: "scope_limitations" as const,
    title: "Scope Limitations",
    icon: Search,
    emptyText: "No significant scope limitations identified.",
    iconColor: "text-yellow-400",
  },
  {
    key: "suggested_followups" as const,
    title: "Suggested Follow-ups",
    icon: ArrowRight,
    emptyText: "No follow-up actions suggested.",
    iconColor: "text-blue-400",
  },
];

export function ResearchGaps({ gaps, onFollowupClick }: ResearchGapsProps) {
  // Don't render if all sections are empty
  const hasAnyGaps =
    gaps.insufficient_evidence.length > 0 ||
    gaps.unresolved_contradictions.length > 0 ||
    gaps.scope_limitations.length > 0 ||
    gaps.suggested_followups.length > 0;

  if (!hasAnyGaps) return null;

  return (
    <Card className="border-amber-900/30 bg-[#1a1600]/40 shadow-lg animate-in fade-in slide-in-from-bottom-2 duration-500">
      <CardHeader className="pb-3">
        <CardTitle className="text-sm font-semibold text-amber-200 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-amber-400" />
          Research Gaps & Limitations
        </CardTitle>
        <p className="text-[11px] text-amber-400/60 mt-1">
          Transparency report — areas where this research may be incomplete or uncertain.
        </p>
      </CardHeader>
      <CardContent className="space-y-4">
        {sectionConfig.map(({ key, title, icon: Icon, emptyText, iconColor }) => {
          const items = gaps[key];
          if (items.length === 0) return null;

          return (
            <div key={key}>
              <div className="flex items-center gap-2 mb-2">
                <Icon className={cn("h-3.5 w-3.5", iconColor)} />
                <h4 className="text-xs font-semibold text-zinc-300 uppercase tracking-wide">
                  {title}
                </h4>
                <span className="text-[10px] text-zinc-500 font-mono">
                  ({items.length})
                </span>
              </div>
              <ul className="space-y-1.5 ml-5">
                {items.map((item, i) => (
                  <li key={i} className="text-[12px] text-zinc-400 leading-relaxed list-disc">
                    {key === "suggested_followups" && onFollowupClick ? (
                      <button
                        onClick={() => onFollowupClick(item)}
                        className="text-left hover:text-amber-300 transition-colors cursor-pointer underline underline-offset-2 decoration-amber-800/50 hover:decoration-amber-500/50"
                      >
                        {item}
                      </button>
                    ) : (
                      item
                    )}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}
