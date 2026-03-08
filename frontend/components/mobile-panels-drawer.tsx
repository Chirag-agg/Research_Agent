"use client";

import React from "react";
import { BarChart3 } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Drawer,
  DrawerContent,
  DrawerHeader,
  DrawerTitle,
  DrawerTrigger,
} from "@/components/ui/drawer";
import { ScrollArea } from "@/components/ui/scroll-area";
import { TrustPanel } from "@/components/trust-panel";
import { MetricsPanel } from "@/components/metrics-panel";
import type { MobilePanelsDrawerProps } from "@/types/research";

export function MobilePanelsDrawer({
  trustMetrics,
  researchMetrics,
  isDeveloperMode,
  onContradictionClick,
  tokenMetrics,
}: MobilePanelsDrawerProps & { tokenMetrics?: { prompt_tokens?: number; completion_tokens?: number; cost_estimate?: number; models_used?: Record<string, number> } }) {
  return (
    <Drawer>
      <DrawerTrigger asChild>
        <Button
          size="sm"
          className="fixed bottom-6 right-6 z-50 xl:hidden shadow-2xl bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 gap-2 rounded-full px-4"
        >
          <BarChart3 className="h-4 w-4" />
          Research Stats
        </Button>
      </DrawerTrigger>
      <DrawerContent className="bg-zinc-950 border-zinc-800 max-h-[80vh]">
        <DrawerHeader className="pb-2">
          <DrawerTitle className="text-zinc-200 text-sm">Research Stats & Trust</DrawerTitle>
        </DrawerHeader>
        <ScrollArea className="px-4 pb-6 max-h-[calc(80vh-60px)]">
          <div className="space-y-4">
            {trustMetrics && (
              <TrustPanel
                metrics={trustMetrics}
                onContradictionClick={onContradictionClick}
              />
            )}
            {researchMetrics && (
              <MetricsPanel
                metrics={researchMetrics}
                isDeveloperMode={isDeveloperMode}
              />
            )}
            {tokenMetrics && (tokenMetrics.prompt_tokens || tokenMetrics.completion_tokens) && (
              <div className="bg-zinc-900/60 border border-zinc-800 rounded-xl p-4 space-y-3">
                <p className="text-xs font-semibold text-zinc-400 uppercase tracking-wider">Token Usage</p>
                <div className="space-y-2">
                  {tokenMetrics.prompt_tokens != null && (
                    <div className="flex justify-between items-center">
                      <span className="text-xs text-zinc-500">Prompt</span>
                      <span className="text-sm font-mono text-zinc-200">{tokenMetrics.prompt_tokens.toLocaleString()}</span>
                    </div>
                  )}
                  {tokenMetrics.completion_tokens != null && (
                    <div className="flex justify-between items-center">
                      <span className="text-xs text-zinc-500">Completion</span>
                      <span className="text-sm font-mono text-zinc-200">{tokenMetrics.completion_tokens.toLocaleString()}</span>
                    </div>
                  )}
                  <div className="flex justify-between items-center pt-1 border-t border-zinc-800">
                    <span className="text-xs text-zinc-400 font-medium">Total</span>
                    <span className="text-sm font-mono font-semibold text-zinc-100">{((tokenMetrics.prompt_tokens || 0) + (tokenMetrics.completion_tokens || 0)).toLocaleString()}</span>
                  </div>
                  {tokenMetrics.cost_estimate != null && tokenMetrics.cost_estimate > 0 && (
                    <div className="flex justify-between items-center pt-1 border-t border-zinc-800">
                      <span className="text-xs text-zinc-500">Est. Cost</span>
                      <span className="text-sm font-mono text-emerald-400">${tokenMetrics.cost_estimate.toFixed(4)}</span>
                    </div>
                  )}
                </div>
              </div>
            )}
            {!trustMetrics && !researchMetrics && (
              <p className="text-sm text-zinc-500 text-center py-8">
                No metrics available yet.
              </p>
            )}
          </div>
        </ScrollArea>
      </DrawerContent>
    </Drawer>
  );
}
