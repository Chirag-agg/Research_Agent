"use client"

import { Zap, Layers, Terminal } from "lucide-react"
import { cn } from "@/lib/utils"
import type { OutputMode, ModeSelectorProps } from "@/types/research"

const modes: {
  id: OutputMode
  label: string
  description: string
  icon: React.ComponentType<{ className?: string }>
}[] = [
  {
    id: "quick",
    label: "Quick Answer",
    description: "2-3 paragraph summary. Key facts only.",
    icon: Zap,
  },
  {
    id: "deep",
    label: "Deep Research",
    description: "Full report with claims and evidence.",
    icon: Layers,
  },
  {
    id: "technical",
    label: "Technical Breakdown",
    description: "Full report plus methodology & stats.",
    icon: Terminal,
  },
]

export function ModeSelector({ selected, onChange }: ModeSelectorProps) {
  return (
    <div className="space-y-2">
      <div className="flex gap-2 overflow-x-auto scrollbar-hide">
        {modes.map((mode) => {
          const Icon = mode.icon
          const isSelected = selected === mode.id
          return (
            <button
              key={mode.id}
              type="button"
              onClick={() => onChange(mode.id)}
              className={cn(
                "flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm font-medium transition-all whitespace-nowrap border",
                "focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1E3A5F]/50",
                isSelected
                  ? "bg-[#1E3A5F] text-white border-[#1E3A5F]"
                  : "bg-black/20 text-zinc-400 border-zinc-700/60 hover:border-[#1E3A5F] hover:text-[#93b4d4]"
              )}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{mode.label}</span>
              <span
                className={cn(
                  "text-[10px] leading-tight hidden md:inline",
                  isSelected ? "text-zinc-300" : "text-zinc-500"
                )}
              >
                — {mode.description}
              </span>
            </button>
          )
        })}
      </div>
      <p className="text-xs text-zinc-500 px-1">
        Choose how detailed and structured your report will be.
      </p>
    </div>
  )
}
