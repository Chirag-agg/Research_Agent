"use client";

import React from "react";
import { ArrowLeftRight } from "lucide-react";
import { Input } from "@/components/ui/input";
import type { ComparisonInputProps } from "@/types/research";

export function ComparisonInput({
  comparisonMode,
  setComparisonMode,
  subjectA,
  setSubjectA,
  subjectB,
  setSubjectB,
}: ComparisonInputProps) {
  return (
    <div className="space-y-2">
      {/* Toggle */}
      <label className="flex items-center gap-2 cursor-pointer select-none group">
        <div
          onClick={() => setComparisonMode(!comparisonMode)}
          className={`relative h-5 w-9 rounded-full transition-colors ${comparisonMode ? "bg-blue-600" : "bg-zinc-800 border border-zinc-700"}`}
        >
          <div
            className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-white transition-transform shadow-sm ${comparisonMode ? "translate-x-4" : ""}`}
          />
        </div>
        <span className="text-[12px] text-zinc-400 group-hover:text-zinc-200 flex items-center gap-1.5">
          <ArrowLeftRight className="h-3.5 w-3.5" />
          Comparison Mode
        </span>
      </label>

      {/* Subject Inputs */}
      {comparisonMode && (
        <div className="flex gap-2 animate-in slide-in-from-top-2 duration-200">
          <div className="flex-1 space-y-1">
            <label className="text-[10px] text-zinc-500 font-semibold uppercase tracking-wider">Subject A</label>
            <Input
              placeholder="e.g. React"
              value={subjectA}
              onChange={(e) => setSubjectA(e.target.value)}
              className="h-8 text-[12px] bg-zinc-900 border-zinc-800 text-zinc-200 placeholder:text-zinc-600"
            />
          </div>
          <div className="flex items-end pb-1 text-zinc-600">
            <ArrowLeftRight className="h-4 w-4" />
          </div>
          <div className="flex-1 space-y-1">
            <label className="text-[10px] text-zinc-500 font-semibold uppercase tracking-wider">Subject B</label>
            <Input
              placeholder="e.g. Vue"
              value={subjectB}
              onChange={(e) => setSubjectB(e.target.value)}
              className="h-8 text-[12px] bg-zinc-900 border-zinc-800 text-zinc-200 placeholder:text-zinc-600"
            />
          </div>
        </div>
      )}
    </div>
  );
}
