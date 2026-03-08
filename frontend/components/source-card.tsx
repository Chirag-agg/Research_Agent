"use client"

import { useState } from "react";
import { Globe, ChevronDown, ChevronUp, ExternalLink, CheckCircle2, XCircle, Info } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface Source {
    url: string;
    reliability?: number;
    reliability_score?: number;
    agent?: string;
    title?: string;
    description?: string;
    content?: string;
    // Source reasoning fields
    relevance_score?: number;
    credibility_score?: number;
    reason_selected?: string | null;
    reason_rejected?: string | null;
    used_in_claims?: boolean;
    claims_supported?: number;
    domain?: string;
}

interface SourceCardProps {
    source: Source;
    index?: number;
    className?: string;
}

function ScoreBar({ value, color }: { value: number; color: string }) {
    const pct = Math.round(value * 100);
    return (
        <div className="flex items-center gap-2">
            <div className="flex-1 h-1.5 rounded-full bg-white/10 overflow-hidden">
                <div className={`h-full rounded-full ${color} transition-all`} style={{ width: `${pct}%` }} />
            </div>
            <span className="text-[10px] text-zinc-400 font-mono w-8 text-right">{value.toFixed(2)}</span>
        </div>
    );
}

export function SourceCard({ source, index, className }: SourceCardProps) {
    const [expanded, setExpanded] = useState(false);
    const [faviconError, setFaviconError] = useState(false);
    const hasReasoning = !!(source.reason_selected || source.reason_rejected || source.relevance_score != null);

    let hostname = "Unknown";
    let displayTitle = source.title;

    try {
        if (source.url) {
            const urlObj = new URL(source.url);
            hostname = urlObj.hostname.replace("www.", "");

            if (!displayTitle) {
                const pathSegments = urlObj.pathname.split('/').filter(p => p.length > 0);
                if (pathSegments.length > 0) {
                    const lastSegment = pathSegments[pathSegments.length - 1];
                    const cleanSegment = lastSegment
                        .replace(/\.html?$/, '')
                        .replace(/\.php$/, '')
                        .replace(/[-_]/g, ' ');
                    displayTitle = cleanSegment.charAt(0).toUpperCase() + cleanSegment.slice(1);
                } else {
                    displayTitle = hostname;
                }
            }
        }
    } catch (e) { }

    const faviconUrl = `https://www.google.com/s2/favicons?domain=${encodeURIComponent(hostname)}&sz=32`;
    const snippet = source.description || (source.content ? source.content.slice(0, 150) + (source.content.length > 150 ? "..." : "") : undefined);
    const reasoningLines = (source.reason_selected || source.reason_rejected || "").split("\n").filter(Boolean);

    return (
        <div className={cn("block group min-w-[200px] max-w-[260px] flex-shrink-0", className)}>
            <Card className={cn(
                "h-full bg-[#18181b] border-zinc-800/50 hover:bg-zinc-900 transition-all duration-200 shadow-none hover:shadow-md rounded-xl overflow-hidden group-hover:border-zinc-700/50",
                expanded && "border-zinc-700/50"
            )}>
                <CardContent className="p-4 flex flex-col h-full gap-3">
                    {/* Header: Icon + Site Name */}
                    <div className="flex items-center gap-2">
                        <div className="h-4 w-4 rounded-full bg-black/40 flex items-center justify-center overflow-hidden shrink-0 border border-white/5">
                            {faviconError ? (
                                <Globe className="h-2.5 w-2.5 text-zinc-500" />
                            ) : (
                                /* eslint-disable-next-line @next/next/no-img-element */
                                <img
                                    src={faviconUrl}
                                    alt=""
                                    className="h-2.5 w-2.5 object-cover opacity-80 group-hover:opacity-100 transition-opacity"
                                    onError={() => setFaviconError(true)}
                                />
                            )}
                        </div>
                        <span className="text-[11px] font-medium text-zinc-400 truncate max-w-[120px]">
                            {hostname}
                        </span>

                        {(index !== undefined) && (
                            <span className="ml-auto text-[10px] font-mono text-zinc-600 group-hover:text-zinc-500 transition-colors">
                                #{index + 1}
                            </span>
                        )}
                    </div>

                    {/* Main Content */}
                    <div className="space-y-1">
                        <a
                            href={source.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="block"
                        >
                            <h4 className="text-[13px] font-semibold text-zinc-200 leading-snug line-clamp-2 hover:text-blue-400 transition-colors">
                                {displayTitle || "Research Source"}
                            </h4>
                        </a>

                        {snippet && !expanded && (
                            <p className="text-[11px] text-zinc-500 leading-normal line-clamp-3 group-hover:text-zinc-400 transition-colors">
                                {snippet}
                            </p>
                        )}
                        {!snippet && !expanded && (
                            <p className="text-[10px] text-zinc-600 truncate opacity-60">
                                {source.url}
                            </p>
                        )}
                    </div>

                    {/* Reasoning Toggle */}
                    {hasReasoning && (
                        <button
                            onClick={(e) => { e.stopPropagation(); setExpanded(!expanded); }}
                            className="flex items-center gap-1 text-[10px] text-zinc-500 hover:text-zinc-300 transition-colors mt-auto pt-1 border-t border-zinc-800/50"
                        >
                            <Info className="h-3 w-3" />
                            <span>{expanded ? "Hide reasoning" : "Why this source?"}</span>
                            {expanded ? <ChevronUp className="h-3 w-3 ml-auto" /> : <ChevronDown className="h-3 w-3 ml-auto" />}
                        </button>
                    )}

                    {/* Expanded Reasoning */}
                    {expanded && hasReasoning && (
                        <div className="space-y-2 animate-in slide-in-from-top-2 duration-200">
                            {/* Scores */}
                            {source.relevance_score != null && (
                                <div>
                                    <p className="text-[10px] text-zinc-500 mb-0.5">Relevance</p>
                                    <ScoreBar value={source.relevance_score} color="bg-blue-500" />
                                </div>
                            )}
                            {source.credibility_score != null && (
                                <div>
                                    <p className="text-[10px] text-zinc-500 mb-0.5">Credibility</p>
                                    <ScoreBar value={source.credibility_score} color="bg-emerald-500" />
                                </div>
                            )}

                            {/* Claims badge */}
                            {source.used_in_claims && (
                                <div className="flex items-center gap-1.5">
                                    <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                                    <span className="text-[10px] text-emerald-400">
                                        Supports {source.claims_supported || 0} claim{(source.claims_supported || 0) !== 1 ? "s" : ""}
                                    </span>
                                </div>
                            )}
                            {source.used_in_claims === false && (
                                <div className="flex items-center gap-1.5">
                                    <XCircle className="h-3 w-3 text-zinc-500" />
                                    <span className="text-[10px] text-zinc-500">Not directly linked to claims</span>
                                </div>
                            )}

                            {/* Reasoning text */}
                            <div className="bg-black/30 rounded-lg px-2.5 py-2 space-y-0.5">
                                {reasoningLines.map((line, i) => (
                                    <p key={i} className={cn(
                                        "text-[10px] leading-relaxed",
                                        i === 0 ? "text-zinc-300 font-medium" : "text-zinc-400"
                                    )}>
                                        {line}
                                    </p>
                                ))}
                            </div>

                            {/* Visit source link */}
                            <a
                                href={source.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="flex items-center gap-1 text-[10px] text-blue-400 hover:text-blue-300 transition-colors"
                            >
                                <ExternalLink className="h-3 w-3" />
                                Visit source
                            </a>
                        </div>
                    )}
                </CardContent>
            </Card>
        </div>
    );
}
