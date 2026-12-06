"use client";

import { useState, type FormEvent } from "react";
import {
  Camera as CameraIcon,
  CheckCircle2,
  Clock,
  MapPin,
  Plus,
  RefreshCw,
  ShieldCheck,
  X,
  XCircle,
} from "lucide-react";
import { createCamera, normalizeCameraStats, normalizeSpeciesStats } from "@/lib/api";
import { getSpeciesStyle } from "@/lib/species";
import type { Camera, StatsSummary } from "@/types/api";

interface AnalyticsNetworkViewProps {
  stats: StatsSummary | null;
  statsError: string | null;
  isLoadingStats: boolean;
  onRefreshStats: () => void;
  cameras: Camera[];
  onCameraCreated: () => void;
}

export function AnalyticsNetworkView({
  stats,
  statsError,
  isLoadingStats,
  onRefreshStats,
  cameras,
  onCameraCreated,
}: AnalyticsNetworkViewProps) {
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [name, setName] = useState("");
  const [location, setLocation] = useState("Fairfield, IA");
  const [latitude, setLatitude] = useState("41.0076");
  const [longitude, setLongitude] = useState("-91.9627");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const speciesCounts = stats ? normalizeSpeciesStats(stats.by_species) : [];
  const cameraCounts = stats ? normalizeCameraStats(stats.by_camera) : [];
  const maxSpeciesCount = Math.max(1, ...speciesCounts.map((item) => item.count));
  const maxCameraCount = Math.max(1, ...cameraCounts.map((item) => item.count));

  const totalSightings = stats?.total_sightings ?? 0;
  const verifiedCount = stats?.verified_count ?? 0;
  const rejectedCount = stats?.rejected_count ?? 0;
  const unreviewedCount = stats?.unreviewed_count ?? 0;
  const reviewedTotal = verifiedCount + rejectedCount;
  const confirmedPrecision =
    reviewedTotal > 0 ? ((verifiedCount / reviewedTotal) * 100).toFixed(1) : "—";

  const handleAddCamera = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!name.trim() || !location.trim()) {
      setFormError("Camera name and location are required.");
      return;
    }

    setIsSubmitting(true);
    setFormError(null);
    try {
      const parsedLat = latitude.trim() ? Number(latitude) : null;
      const parsedLng = longitude.trim() ? Number(longitude) : null;
      await createCamera({
        name: name.trim(),
        location: location.trim(),
        latitude: parsedLat !== null && Number.isFinite(parsedLat) ? parsedLat : null,
        longitude: parsedLng !== null && Number.isFinite(parsedLng) ? parsedLng : null,
      });
      setName("");
      setLocation("Fairfield, IA");
      setIsModalOpen(false);
      onCameraCreated();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to register camera station.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header & Refresh */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            Analytics &amp; Fairfield Camera Network
          </h2>
          <p className="text-xs text-slate-400">
            Species distribution, verification audit metrics, and Jefferson County sensor stations
          </p>
        </div>
        <button
          type="button"
          onClick={onRefreshStats}
          disabled={isLoadingStats}
          className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isLoadingStats ? "animate-spin" : ""}`} />
          Refresh Analytics
        </button>
      </div>

      {statsError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          {statsError}
        </div>
      )}

      {/* Verification Status Summary KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Total Sightings</span>
            <ShieldCheck className="h-4 w-4 text-sky-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-100">{totalSightings}</p>
          <p className="mt-1 text-[11px] text-slate-500">
            Precision on reviewed: <span className="text-slate-300">{confirmedPrecision}%</span>
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Verified (True Positives)</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-emerald-300">{verifiedCount}</p>
          <p className="mt-1 text-[11px] text-slate-500">Human-confirmed wildlife events</p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Rejected (False Positives)</span>
            <XCircle className="h-4 w-4 text-rose-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-rose-300">{rejectedCount}</p>
          <p className="mt-1 text-[11px] text-slate-500">Filtered background / foliage FPs</p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Pending Review</span>
            <Clock className="h-4 w-4 text-amber-400" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-amber-300">{unreviewedCount}</p>
          <p className="mt-1 text-[11px] text-slate-500">Awaiting human verification</p>
        </div>
      </section>

      {/* Charts Row */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Species Breakdown Bar Chart */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
          <h3 className="text-sm font-semibold text-slate-100">Species Breakdown</h3>
          <p className="mb-4 text-xs text-slate-400">
            Detections grouped by predicted wildlife class
          </p>

          {speciesCounts.length === 0 ? (
            <div className="flex h-44 items-center justify-center text-xs text-slate-500">
              No species detections recorded yet.
            </div>
          ) : (
            <div className="space-y-3.5">
              {speciesCounts.map((item) => {
                const style = getSpeciesStyle(item.species);
                const widthPct = Math.max(4, Math.round((item.count / maxSpeciesCount) * 100));
                const sharePct =
                  totalSightings > 0 ? ((item.count / totalSightings) * 100).toFixed(1) : "0.0";
                return (
                  <div key={item.species} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="flex items-center gap-2 font-medium text-slate-200">
                        <span className={`h-2 w-2 rounded-full ${style.dotClass}`} />
                        {style.label}
                      </span>
                      <span className="font-mono text-slate-300">
                        {item.count}{" "}
                        <span className="text-slate-500">({sharePct}%)</span>
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${style.barClass}`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Camera Activity Breakdown */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
          <h3 className="text-sm font-semibold text-slate-100">Sightings by Camera Station</h3>
          <p className="mb-4 text-xs text-slate-400">
            Activity volume across Fairfield, IA deployment sites
          </p>

          {cameraCounts.length === 0 ? (
            <div className="flex h-44 items-center justify-center text-xs text-slate-500">
              No camera activity recorded yet.
            </div>
          ) : (
            <div className="space-y-3.5">
              {cameraCounts.map((item) => {
                const widthPct = Math.max(4, Math.round((item.count / maxCameraCount) * 100));
                return (
                  <div key={item.camera_name} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200">{item.camera_name}</span>
                      <span className="font-mono text-slate-300">{item.count}</span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-sky-500 transition-all duration-300"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Camera Stations Network List + Add Camera Button */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <CameraIcon className="h-4 w-4 text-emerald-400" />
              Fairfield, IA Camera Stations ({cameras.length})
            </h3>
            <p className="text-xs text-slate-400">
              Registered edge camera nodes in Jefferson County
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setFormError(null);
              setIsModalOpen(true);
            }}
            className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
          >
            <Plus className="h-4 w-4" />
            Add Camera Station
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {cameras.length === 0 ? (
            <div className="col-span-full rounded-xl border border-slate-800 bg-slate-950/60 p-6 text-center text-xs text-slate-500">
              No cameras returned from backend.
            </div>
          ) : (
            cameras.map((cam) => (
              <div
                key={cam.id}
                className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 transition hover:border-slate-700"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-semibold text-slate-100">{cam.name}</h4>
                    <p className="mt-1 flex items-center gap-1 text-xs text-slate-400">
                      <MapPin className="h-3.5 w-3.5 text-emerald-400" />
                      {cam.location}
                    </p>
                  </div>
                  <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                    {cam.status ?? "active"}
                  </span>
                </div>
                <div className="mt-3 flex items-center justify-between border-t border-slate-800/80 pt-2.5 text-[11px] text-slate-500">
                  <span className="font-mono">ID #{cam.id}</span>
                  {cam.latitude != null && cam.longitude != null ? (
                    <span className="font-mono">
                      {cam.latitude.toFixed(4)}, {cam.longitude.toFixed(4)}
                    </span>
                  ) : (
                    <span>Fairfield, IA</span>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      </section>

      {/* Add Camera Modal */}
      {isModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="add-camera-modal-title"
        >
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-5 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h3 id="add-camera-modal-title" className="text-base font-semibold text-slate-100">
                Register Camera Station
              </h3>
              <button
                type="button"
                onClick={() => setIsModalOpen(false)}
                className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={(e) => void handleAddCamera(e)} className="space-y-4">
              <div>
                <label
                  htmlFor="camera-name"
                  className="mb-1 block text-xs font-medium text-slate-300"
                >
                  Station Name
                </label>
                <input
                  id="camera-name"
                  type="text"
                  required
                  placeholder="e.g. Maasdam Barns Trail"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-emerald-500"
                />
              </div>

              <div>
                <label
                  htmlFor="camera-location"
                  className="mb-1 block text-xs font-medium text-slate-300"
                >
                  Location
                </label>
                <input
                  id="camera-location"
                  type="text"
                  required
                  placeholder="e.g. Fairfield, IA"
                  value={location}
                  onChange={(e) => setLocation(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-emerald-500"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="camera-lat"
                    className="mb-1 block text-xs font-medium text-slate-300"
                  >
                    Latitude (optional)
                  </label>
                  <input
                    id="camera-lat"
                    type="number"
                    step="any"
                    value={latitude}
                    onChange={(e) => setLatitude(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 outline-none focus:border-emerald-500"
                  />
                </div>
                <div>
                  <label
                    htmlFor="camera-lng"
                    className="mb-1 block text-xs font-medium text-slate-300"
                  >
                    Longitude (optional)
                  </label>
                  <input
                    id="camera-lng"
                    type="number"
                    step="any"
                    value={longitude}
                    onChange={(e) => setLongitude(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 outline-none focus:border-emerald-500"
                  />
                </div>
              </div>

              {formError && (
                <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
                  {formError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setIsModalOpen(false)}
                  className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isSubmitting}
                  className="rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
                >
                  {isSubmitting ? "Saving..." : "Register Camera"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
