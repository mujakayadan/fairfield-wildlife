"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  Filter,
  RefreshCw,
  X,
} from "lucide-react";
import { getSightings, resolveMediaUrl, verifySighting } from "@/lib/api";
import { getSpeciesStyle } from "@/lib/species";
import { WILDLIFE_SPECIES, type Camera, type Sighting } from "@/types/api";

interface SightingsReviewViewProps {
  cameras: Camera[];
  refreshToken: number;
  onVerificationChanged: () => void;
}

const PAGE_SIZE = 15;

export function SightingsReviewView({
  cameras,
  refreshToken,
  onVerificationChanged,
}: SightingsReviewViewProps) {
  const [speciesFilter, setSpeciesFilter] = useState<string>("");
  const [cameraFilter, setCameraFilter] = useState<string>("");
  const [verifiedFilter, setVerifiedFilter] = useState<"" | "true" | "false">("");
  const [offset, setOffset] = useState<number>(0);

  const [items, setItems] = useState<Sighting[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [updatingId, setUpdatingId] = useState<number | null>(null);

  const loadSightings = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await getSightings({
        species: speciesFilter || undefined,
        camera_id: cameraFilter || undefined,
        verified: verifiedFilter || undefined,
        limit: PAGE_SIZE,
        offset,
      });
      setItems(res.items);
      setTotal(res.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sightings.");
    } finally {
      setIsLoading(false);
    }
  }, [speciesFilter, cameraFilter, verifiedFilter, offset]);

  useEffect(() => {
    let active = true;
    const fetchInitial = async () => {
      try {
        const res = await getSightings({
          species: speciesFilter || undefined,
          camera_id: cameraFilter || undefined,
          verified: verifiedFilter || undefined,
          limit: PAGE_SIZE,
          offset,
        });
        if (active) {
          setItems(res.items);
          setTotal(res.total);
          setError(null);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load sightings.");
        }
      } finally {
        if (active) {
          setIsLoading(false);
        }
      }
    };

    void fetchInitial();
    return () => {
      active = false;
    };
  }, [speciesFilter, cameraFilter, verifiedFilter, offset, refreshToken]);

  const handleVerify = async (sightingId: number, verified: boolean) => {
    setUpdatingId(sightingId);
    setError(null);
    try {
      const updated = await verifySighting(sightingId, verified);
      setItems((prev) =>
        prev.map((item) => (item.id === sightingId ? { ...item, ...updated, verified } : item)),
      );
      onVerificationChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update verification status.");
    } finally {
      setUpdatingId(null);
    }
  };

  const cameraNameById = new Map<number, string>();
  for (const cam of cameras) {
    cameraNameById.set(cam.id, cam.name);
  }

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-5">
      {/* Filter Toolbar */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 shadow-lg">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <label
                htmlFor="filter-species"
                className="mb-1 flex items-center gap-1 text-xs font-medium text-slate-400"
              >
                <Filter className="h-3 w-3" />
                Species
              </label>
              <select
                id="filter-species"
                value={speciesFilter}
                onChange={(e) => {
                  setSpeciesFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 outline-none focus:border-emerald-500"
              >
                <option value="">All species</option>
                {WILDLIFE_SPECIES.map((sp) => (
                  <option key={sp} value={sp}>
                    {sp.charAt(0).toUpperCase() + sp.slice(1)}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="filter-camera"
                className="mb-1 block text-xs font-medium text-slate-400"
              >
                Camera Station
              </label>
              <select
                id="filter-camera"
                value={cameraFilter}
                onChange={(e) => {
                  setCameraFilter(e.target.value);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 outline-none focus:border-emerald-500"
              >
                <option value="">All cameras</option>
                {cameras.map((cam) => (
                  <option key={cam.id} value={String(cam.id)}>
                    {cam.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="filter-verified"
                className="mb-1 block text-xs font-medium text-slate-400"
              >
                Verification Status
              </label>
              <select
                id="filter-verified"
                value={verifiedFilter}
                onChange={(e) => {
                  const val = e.target.value as "" | "true" | "false";
                  setVerifiedFilter(val);
                  setOffset(0);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100 outline-none focus:border-emerald-500"
              >
                <option value="">All statuses</option>
                <option value="true">Confirmed (True Positive)</option>
                <option value="false">Rejected (False Positive)</option>
              </select>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="text-xs text-slate-400">
              Showing <span className="font-mono text-slate-200">{items.length}</span> of{" "}
              <span className="font-mono text-slate-200">{total}</span> sightings
            </span>
            <button
              type="button"
              onClick={() => void loadSightings()}
              disabled={isLoading}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* Helpful HITL callout */}
        <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 px-3 py-2 text-xs text-amber-200/90">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            Human-in-the-Loop Review: Confirm true wildlife detections or reject background false
            positives (e.g., low-confidence squirrel foliage FPs) to curate clean audit metrics.
          </span>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Sightings Table */}
      <section className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/60 shadow-lg">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/80 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Snapshot</th>
                <th className="px-4 py-3">Species</th>
                <th className="px-4 py-3">Confidence</th>
                <th className="px-4 py-3">Camera Station</th>
                <th className="px-4 py-3">Timestamp</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Human Review</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {isLoading && items.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-xs text-slate-400">
                    Loading sightings...
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-xs text-slate-500">
                    No sightings match the current filters.
                  </td>
                </tr>
              ) : (
                items.map((sighting) => {
                  const style = getSpeciesStyle(sighting.species);
                  const thumbUrl = resolveMediaUrl(sighting.snapshot_url ?? sighting.media_url);
                  const cameraLabel =
                    sighting.camera_name ??
                    cameraNameById.get(sighting.camera_id) ??
                    `Camera #${sighting.camera_id}`;
                  const isUpdating = updatingId === sighting.id;

                  return (
                    <tr key={sighting.id} className="hover:bg-slate-800/30">
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">
                        #{sighting.id}
                      </td>
                      <td className="px-4 py-3">
                        {thumbUrl ? (
                          <img
                            src={thumbUrl}
                            alt={`${sighting.species} sighting #${sighting.id}`}
                            className="h-11 w-16 rounded-md border border-slate-700 object-cover"
                          />
                        ) : (
                          <div className="flex h-11 w-16 items-center justify-center rounded-md border border-slate-800 bg-slate-950 text-[10px] text-slate-600">
                            No img
                          </div>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${style.badgeClass}`}
                          >
                            <span className={`h-1.5 w-1.5 rounded-full ${style.dotClass}`} />
                            {style.label}
                          </span>
                          {sighting.species.toLowerCase() === "squirrel" &&
                            sighting.confidence < 0.5 && (
                              <span className="rounded bg-rose-500/10 px-1.5 py-0.5 text-[10px] text-rose-300">
                                Check FP
                              </span>
                            )}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className={`h-full ${style.barClass}`}
                              style={{ width: `${Math.min(100, sighting.confidence * 100)}%` }}
                            />
                          </div>
                          <span className="font-mono text-xs text-slate-200">
                            {(sighting.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-300">{cameraLabel}</td>
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">
                        {new Date(sighting.created_at).toLocaleString()}
                      </td>
                      <td className="px-4 py-3">
                        {sighting.verified === true ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
                            <Check className="h-3 w-3" />
                            Verified
                          </span>
                        ) : sighting.verified === false ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300">
                            <X className="h-3 w-3" />
                            Rejected FP
                          </span>
                        ) : (
                          <span className="inline-flex rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300">
                            Unreviewed
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={isUpdating || sighting.verified === true}
                            onClick={() => void handleVerify(sighting.id, true)}
                            className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-40"
                          >
                            <Check className="h-3.5 w-3.5" />
                            Confirm
                          </button>
                          <button
                            type="button"
                            disabled={isUpdating || sighting.verified === false}
                            onClick={() => void handleVerify(sighting.id, false)}
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
                          >
                            <X className="h-3.5 w-3.5" />
                            Reject
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex items-center justify-between border-t border-slate-800 bg-slate-950/60 px-4 py-3 text-xs text-slate-400">
          <span>
            Page <span className="font-mono text-slate-200">{currentPage}</span> of{" "}
            <span className="font-mono text-slate-200">{totalPages}</span>
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0 || isLoading}
              onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
              className="flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              disabled={offset + PAGE_SIZE >= total || isLoading}
              onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
              className="flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
