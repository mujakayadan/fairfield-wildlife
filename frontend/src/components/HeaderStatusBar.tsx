"use client";

import { Activity, BarChart3, CheckSquare, Radio, RefreshCw, ShieldAlert } from "lucide-react";
import type { HealthStatus } from "@/types/api";

export type DashboardTab = "lab" | "review" | "analytics";

interface HeaderStatusBarProps {
  activeTab: DashboardTab;
  onSelectTab: (tab: DashboardTab) => void;
  health: HealthStatus | null;
  healthError: string | null;
  isCheckingHealth: boolean;
  onRefreshHealth: () => void;
  unreviewedCount: number | null;
}

const TABS: Array<{ id: DashboardTab; label: string; icon: typeof Radio }> = [
  { id: "lab", label: "Live Surveillance & Inference Lab", icon: Radio },
  { id: "review", label: "Sightings & Review", icon: CheckSquare },
  { id: "analytics", label: "Analytics & Camera Network", icon: BarChart3 },
];

export function HeaderStatusBar({
  activeTab,
  onSelectTab,
  health,
  healthError,
  isCheckingHealth,
  onRefreshHealth,
  unreviewedCount,
}: HeaderStatusBarProps) {
  const isOnline = health?.status === "ok" || health?.status === "healthy";

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-3 py-3.5 md:flex-row md:items-center md:justify-between">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-slate-100 sm:text-lg">
                  Fairfield Wildlife Surveillance
                </h1>
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                  v2.0
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Jefferson County, IA · Edge-Cloud Detection &amp; Human-in-the-Loop Verification
              </p>
            </div>
          </div>

          {/* Backend Health Pill */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div
              className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs ${
                isOnline
                  ? "border-emerald-500/30 bg-emerald-950/40 text-emerald-200"
                  : "border-rose-500/30 bg-rose-950/40 text-rose-200"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  isOnline ? "animate-pulse bg-emerald-400" : "bg-rose-400"
                }`}
              />
              {isOnline && health ? (
                <span>
                  API Online ·{" "}
                  <span className="font-mono text-emerald-300">{health.detector_backend}</span>
                  {health.model_loaded ? " (model loaded)" : " (fallback/unloaded)"}
                </span>
              ) : (
                <span className="flex items-center gap-1">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  {healthError ? `Backend offline: ${healthError}` : "Checking backend..."}
                </span>
              )}
              <button
                type="button"
                onClick={onRefreshHealth}
                disabled={isCheckingHealth}
                title="Refresh backend health"
                className="ml-1 rounded p-0.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${isCheckingHealth ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="-mb-px flex gap-1 overflow-x-auto" aria-label="Dashboard sections">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectTab(tab.id)}
                className={`group flex shrink-0 items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                  isActive
                    ? "border-emerald-400 text-emerald-300"
                    : "border-transparent text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${
                    isActive ? "text-emerald-400" : "text-slate-500 group-hover:text-slate-300"
                  }`}
                />
                <span>{tab.label}</span>
                {tab.id === "review" && unreviewedCount !== null && unreviewedCount > 0 && (
                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                    {unreviewedCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
