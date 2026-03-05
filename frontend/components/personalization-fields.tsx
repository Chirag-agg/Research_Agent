"use client"

import { useState } from "react"
import { ChevronDown, ChevronUp } from "lucide-react"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import type {
  AudienceType,
  ExpertiseLevel,
  PersonalizationFieldsProps,
} from "@/types/research"

const audienceOptions: { value: AudienceType; label: string }[] = [
  { value: "myself", label: "Just me" },
  { value: "team", label: "My team" },
  { value: "executive", label: "An executive" },
  { value: "client", label: "A client" },
  { value: "academic", label: "Academic review" },
]

const expertiseOptions: { value: ExpertiseLevel; label: string }[] = [
  { value: "beginner", label: "New to this topic" },
  { value: "intermediate", label: "Some familiarity" },
  { value: "expert", label: "Deep expertise" },
]

function audienceLabel(val: AudienceType): string {
  return audienceOptions.find((o) => o.value === val)?.label ?? val
}

function expertiseLabel(val: ExpertiseLevel): string {
  return expertiseOptions.find((o) => o.value === val)?.label ?? val
}

export function PersonalizationFields({
  audience,
  expertiseLevel,
  onAudienceChange,
  onExpertiseLevelChange,
}: PersonalizationFieldsProps) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div className="space-y-2">
      {/* Toggle row */}
      <button
        type="button"
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 text-xs text-zinc-400 hover:text-zinc-200 transition-colors"
      >
        {expanded ? (
          <ChevronUp className="h-3 w-3" />
        ) : (
          <ChevronDown className="h-3 w-3" />
        )}
        <span className="font-medium">Customize output</span>
      </button>

      {/* Collapsed summary */}
      {!expanded && (
        <p className="text-[11px] text-zinc-500 px-1">
          Output for: {audienceLabel(audience)} · {expertiseLabel(expertiseLevel)}
        </p>
      )}

      {/* Expanded dropdowns */}
      {expanded && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <label className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider">
              Who is this for?
            </label>
            <Select
              value={audience}
              onValueChange={(v) => onAudienceChange(v as AudienceType)}
            >
              <SelectTrigger className="h-9 bg-black/30 border-zinc-700 text-zinc-200 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="bg-zinc-900 border-zinc-700">
                {audienceOptions.map((opt) => (
                  <SelectItem
                    key={opt.value}
                    value={opt.value}
                    className="text-zinc-200 focus:bg-zinc-800 focus:text-white"
                  >
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-1.5">
            <label className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider">
              Your background on this topic?
            </label>
            <Select
              value={expertiseLevel}
              onValueChange={(v) =>
                onExpertiseLevelChange(v as ExpertiseLevel)
              }
            >
              <SelectTrigger className="h-9 bg-black/30 border-zinc-700 text-zinc-200 text-sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="bg-zinc-900 border-zinc-700">
                {expertiseOptions.map((opt) => (
                  <SelectItem
                    key={opt.value}
                    value={opt.value}
                    className="text-zinc-200 focus:bg-zinc-800 focus:text-white"
                  >
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
      )}
    </div>
  )
}
