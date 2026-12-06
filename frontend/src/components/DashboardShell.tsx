"use client";

import { useCallback, useEffect, useState } from "react";
import { AnalyticsNetworkView } from "@/components/AnalyticsNetworkView";
import { type DashboardTab, HeaderStatusBar } from "@/components/HeaderStatusBar";
import { InferenceLabView } from "@/components/InferenceLabView";
import { SightingsReviewView } from "@/components/SightingsReviewView";
import { getCameras, getHealth, getStatsSummary } from "@/lib/api";
import type { Camera, HealthStatus, StatsSummary } from "@/types/api";

export function DashboardShell() {
  const [activeTab, setActiveTab] = useState<DashboardTab>("lab");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(true);

  const [cameras, setCameras] = useState<Camera[]>([]);
  const [stats, setStats] = useState<StatsSummary | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);
  const [isLoadingStats, setIsLoadingStats] = useState<boolean>(true);
  const [refreshToken, setRefreshToken] = useState<number>(0);

  const fetchHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      const data = await getHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Unreachable");
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  const fetchCameras = useCallback(async () => {
    try {
      const data = await getCameras();
      setCameras(data);
    } catch {
      // Keep existing camera list if backend is temporarily unreachable
    }
  }, []);

  const fetchStats = useCallback(async () => {
    setIsLoadingStats(true);
    try {
      const data = await getStatsSummary();
      setStats(data);
      setStatsError(null);
    } catch (err) {
      setStatsError(err instanceof Error ? err.message : "Failed to load summary stats.");
    } finally {
      setIsLoadingStats(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const healthData = await getHealth();
        if (active) {
          setHealth(healthData);
          setHealthError(null);
        }
      } catch (err) {
        if (active) {
          setHealth(null);
          setHealthError(err instanceof Error ? err.message : "Unreachable");
        }
      } finally {
        if (active) {
          setIsCheckingHealth(false);
        }
      }

      try {
        const cameraData = await getCameras();
        if (active) {
          setCameras(cameraData);
        }
      } catch {
        // Keep existing camera list if backend is temporarily unreachable
      }

      try {
        const statsData = await getStatsSummary();
        if (active) {
          setStats(statsData);
          setStatsError(null);
        }
      } catch (err) {
        if (active) {
          setStatsError(err instanceof Error ? err.message : "Failed to load summary stats.");
        }
      } finally {
        if (active) {
          setIsLoadingStats(false);
        }
      }
    };

    void init();
    return () => {
      active = false;
    };
  }, []);

  const handleDataMutated = useCallback(() => {
    setRefreshToken((prev) => prev + 1);
    void fetchStats();
  }, [fetchStats]);

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      <HeaderStatusBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        onRefreshHealth={() => {
          void fetchHealth();
          void fetchCameras();
          void fetchStats();
        }}
        unreviewedCount={stats ? stats.unreviewed_count : null}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {activeTab === "lab" && (
          <InferenceLabView cameras={cameras} onDetectionComplete={handleDataMutated} />
        )}
        {activeTab === "review" && (
          <SightingsReviewView
            cameras={cameras}
            refreshToken={refreshToken}
            onVerificationChanged={handleDataMutated}
          />
        )}
        {activeTab === "analytics" && (
          <AnalyticsNetworkView
            stats={stats}
            statsError={statsError}
            isLoadingStats={isLoadingStats}
            onRefreshStats={() => void fetchStats()}
            cameras={cameras}
            onCameraCreated={() => {
              void fetchCameras();
              void fetchStats();
            }}
          />
        )}
      </main>
    </div>
  );
}
