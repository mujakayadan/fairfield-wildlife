"use client";

import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera as CameraIcon,
  Clock,
  FileImage,
  FileVideo,
  Pause,
  Play,
  Radio,
  SlidersHorizontal,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import {
  detectImage,
  detectVideo,
  formatBBox,
  getAlertsStreamUrl,
  resolveMediaUrl,
} from "@/lib/api";
import { getSpeciesStyle } from "@/lib/species";
import type {
  AlertEvent,
  Camera,
  DetectionItem,
  ImageDetectResponse,
  VideoDetectResponse,
} from "@/types/api";

interface InferenceLabViewProps {
  cameras: Camera[];
  onDetectionComplete: () => void;
}

type MediaMode = "image" | "video";

export function InferenceLabView({ cameras, onDetectionComplete }: InferenceLabViewProps) {
  const [mode, setMode] = useState<MediaMode>("image");
  const [selectedCameraId, setSelectedCameraId] = useState<number>(1);
  const [confidence, setConfidence] = useState<number>(0.35);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imageResult, setImageResult] = useState<ImageDetectResponse | null>(null);
  const [videoResult, setVideoResult] = useState<VideoDetectResponse | null>(null);

  // Real-time SSE Alert Feed state
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);
  const [sseStatus, setSseStatus] = useState<"connecting" | "connected" | "error">("connecting");
  const [isSsePaused, setIsSsePaused] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewUrlRef = useRef<string | null>(null);

  const effectiveCameraId = cameras.some((cam) => cam.id === selectedCameraId)
    ? selectedCameraId
    : (cameras[0]?.id ?? 1);

  // Cleanup object URL on unmount
  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  // Subscribe to SSE /api/alerts/stream
  useEffect(() => {
    if (isSsePaused) {
      return;
    }

    const streamUrl = getAlertsStreamUrl();
    const eventSource = new EventSource(streamUrl);

    const handleIncoming = (rawData: string) => {
      if (!rawData) {
        return;
      }
      try {
        const parsed = JSON.parse(rawData) as Record<string, unknown>;
        // Ignore heartbeat/ping payloads that lack species
        if (typeof parsed.species !== "string") {
          return;
        }
        const nextAlert: AlertEvent = {
          id:
            typeof parsed.id === "string" || typeof parsed.id === "number"
              ? String(parsed.id)
              : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          species: parsed.species,
          confidence: typeof parsed.confidence === "number" ? parsed.confidence : 0,
          camera_id: typeof parsed.camera_id === "number" ? parsed.camera_id : null,
          camera_name: typeof parsed.camera_name === "string" ? parsed.camera_name : null,
          timestamp:
            typeof parsed.timestamp === "string"
              ? parsed.timestamp
              : new Date().toISOString(),
          media_url: typeof parsed.media_url === "string" ? parsed.media_url : null,
          track_id: typeof parsed.track_id === "number" ? parsed.track_id : null,
        };
        setAlerts((prev) => [nextAlert, ...prev].slice(0, 50));
      } catch {
        // Ignore non-JSON keepalive comments or malformed chunks
      }
    };

    eventSource.onopen = () => {
      setSseStatus("connected");
    };

    eventSource.onmessage = (event) => {
      handleIncoming(event.data);
    };

    const handleNamedAlert = (event: MessageEvent<string>) => {
      handleIncoming(event.data);
    };
    eventSource.addEventListener("alert", handleNamedAlert);
    eventSource.addEventListener("detection", handleNamedAlert);

    eventSource.onerror = () => {
      setSseStatus("error");
    };

    return () => {
      eventSource.removeEventListener("alert", handleNamedAlert);
      eventSource.removeEventListener("detection", handleNamedAlert);
      eventSource.close();
    };
  }, [isSsePaused]);

  const handleFileSelection = (file: File | null) => {
    if (!file) {
      return;
    }
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setPreviewUrl(nextUrl);
    setError(null);
    setImageResult(null);
    setVideoResult(null);
    if (file.type.startsWith("video/")) {
      setMode("video");
    } else if (file.type.startsWith("image/")) {
      setMode("image");
    }
    setSelectedFile(file);
  };

  const handleRunInference = async () => {
    if (!selectedFile) {
      setError("Please select an image or video file to analyze.");
      return;
    }
    setIsRunning(true);
    setError(null);
    setImageResult(null);
    setVideoResult(null);

    try {
      if (mode === "image") {
        const result = await detectImage(selectedFile, effectiveCameraId, confidence);
        setImageResult(result);
      } else {
        const result = await detectVideo(selectedFile, effectiveCameraId, confidence);
        setVideoResult(result);
      }
      onDetectionComplete();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Inference request failed.";
      setError(message);
    } finally {
      setIsRunning(false);
    }
  };

  const displayedSseStatus = isSsePaused ? "paused" : sseStatus;

  const activeDetections: DetectionItem[] =
    mode === "image" ? (imageResult?.detections ?? []) : (videoResult?.detections ?? []);

  const annotatedSnapshotUrl = resolveMediaUrl(imageResult?.snapshot_url);
  const annotatedClipUrl = resolveMediaUrl(videoResult?.clip_url);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left 8 cols: Inference Controls + Annotated Output + BBox Table */}
      <div className="space-y-6 lg:col-span-8">
        {/* Controls Card */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Inference Lab &amp; Media Upload
              </h2>
              <p className="text-xs text-slate-400">
                Run YOLOv8 / ONNX wildlife detection with ByteTrack deduplication
              </p>
            </div>

            <div className="inline-flex rounded-lg border border-slate-700/80 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => {
                  setMode("image");
                  setImageResult(null);
                  setVideoResult(null);
                }}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  mode === "image"
                    ? "bg-emerald-500/20 text-emerald-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <FileImage className="h-3.5 w-3.5" />
                Image
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode("video");
                  setImageResult(null);
                  setVideoResult(null);
                }}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  mode === "video"
                    ? "bg-emerald-500/20 text-emerald-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <FileVideo className="h-3.5 w-3.5" />
                Video (ByteTrack)
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {/* Camera Selector */}
            <div>
              <label
                htmlFor="lab-camera-select"
                className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300"
              >
                <CameraIcon className="h-3.5 w-3.5 text-emerald-400" />
                Camera Station
              </label>
              <select
                id="lab-camera-select"
                value={effectiveCameraId}
                onChange={(e) => setSelectedCameraId(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none transition focus:border-emerald-500"
              >
                {cameras.length === 0 ? (
                  <option value={1}>Default Camera (#1)</option>
                ) : (
                  cameras.map((cam) => (
                    <option key={cam.id} value={cam.id}>
                      {cam.name} — {cam.location}
                    </option>
                  ))
                )}
              </select>
            </div>

            {/* Confidence Threshold Slider */}
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-300">
                <span className="flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-emerald-400" />
                  Confidence Threshold
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-emerald-300">
                  {confidence.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
                className="mt-2 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-emerald-400"
              />
              <div className="mt-1 flex justify-between text-[10px] text-slate-500">
                <span>0.10 (High Recall)</span>
                <span>0.50</span>
                <span>0.95 (High Precision)</span>
              </div>
            </div>
          </div>

          {/* Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              const dropped = e.dataTransfer.files[0] ?? null;
              handleFileSelection(dropped);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`mt-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition ${
              isDragging
                ? "border-emerald-400 bg-emerald-500/10"
                : "border-slate-700/80 bg-slate-950/60 hover:border-slate-600 hover:bg-slate-900/60"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={mode === "image" ? "image/*" : "video/*"}
              className="hidden"
              onChange={(e) => handleFileSelection(e.target.files?.[0] ?? null)}
            />
            <Upload className="mb-2 h-7 w-7 text-emerald-400" />
            {selectedFile ? (
              <div>
                <p className="text-sm font-medium text-slate-100">{selectedFile.name}</p>
                <p className="mt-0.5 text-xs text-slate-400">
                  {(selectedFile.size / 1024).toFixed(1)} KB · Click or drop to replace
                </p>
              </div>
            ) : (
              <div>
                <p className="text-sm font-medium text-slate-200">
                  Drop a camera-trap {mode} here, or click to browse
                </p>
                <p className="mt-0.5 text-xs text-slate-500">
                  {mode === "image"
                    ? "Supports JPG, PNG, WebP"
                    : "Supports MP4, MOV, AVI, WebM"}
                </p>
              </div>
            )}
          </div>

          {error && (
            <div className="mt-4 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-3.5 py-2.5 text-xs text-rose-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}

          <div className="mt-4 flex items-center justify-end gap-3">
            {selectedFile && (
              <button
                type="button"
                onClick={() => {
                  if (previewUrlRef.current) {
                    URL.revokeObjectURL(previewUrlRef.current);
                    previewUrlRef.current = null;
                  }
                  setPreviewUrl(null);
                  setSelectedFile(null);
                  setImageResult(null);
                  setVideoResult(null);
                  setError(null);
                }}
                className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800"
              >
                Clear
              </button>
            )}
            <button
              type="button"
              onClick={handleRunInference}
              disabled={isRunning || !selectedFile}
              className="flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Zap className="h-4 w-4" />
              {isRunning
                ? "Running Inference..."
                : mode === "image"
                  ? "Detect Image"
                  : "Detect & Track Video"}
            </button>
          </div>
        </section>

        {/* Results & Annotated Media Preview */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-semibold text-slate-100">
              Annotated Detection Output
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {imageResult && (
                <span className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-emerald-300">
                  <Clock className="h-3.5 w-3.5" />
                  {imageResult.inference_ms.toFixed(1)} ms
                </span>
              )}
              {videoResult && (
                <>
                  <span className="flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-emerald-300">
                    <Clock className="h-3.5 w-3.5" />
                    {videoResult.inference_ms.toFixed(1)} ms
                  </span>
                  <span className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-sky-300">
                    {videoResult.unique_tracks} unique tracks
                  </span>
                  <span className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-slate-300">
                    {videoResult.frames_processed} frames
                  </span>
                </>
              )}
            </div>
          </div>

          {/* Media Display */}
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
            {mode === "image" && (annotatedSnapshotUrl || previewUrl) ? (
              <img
                src={annotatedSnapshotUrl ?? previewUrl ?? ""}
                alt="Wildlife detection result"
                className="max-h-[420px] w-full object-contain"
              />
            ) : mode === "video" && (annotatedClipUrl || previewUrl) ? (
              <video
                src={annotatedClipUrl ?? previewUrl ?? ""}
                controls
                className="max-h-[420px] w-full"
              />
            ) : (
              <div className="flex h-56 flex-col items-center justify-center text-slate-500">
                <Radio className="mb-2 h-8 w-8 text-slate-700" />
                <p className="text-sm">Upload media and run inference to view annotated output</p>
              </div>
            )}
          </div>

          {/* Bounding Box Table */}
          <div className="mt-5">
            <h4 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Bounding Box Detections ({activeDetections.length})
            </h4>
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-800 bg-slate-950/80 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">Species</th>
                    <th className="px-4 py-2.5">Confidence</th>
                    <th className="px-4 py-2.5">Track ID</th>
                    <th className="px-4 py-2.5">Bounding Box [x1, y1, x2, y2]</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeDetections.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="px-4 py-6 text-center text-xs text-slate-500">
                        {imageResult || videoResult
                          ? "No detections above the selected confidence threshold."
                          : "No detections yet."}
                      </td>
                    </tr>
                  ) : (
                    activeDetections.map((det, idx) => {
                      const style = getSpeciesStyle(det.species);
                      return (
                        <tr key={`${det.species}-${idx}`} className="hover:bg-slate-800/30">
                          <td className="px-4 py-2.5">
                            <span
                              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${style.badgeClass}`}
                            >
                              <span className={`h-1.5 w-1.5 rounded-full ${style.dotClass}`} />
                              {style.label}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs text-slate-200">
                            {(det.confidence * 100).toFixed(1)}%
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs text-slate-400">
                            {det.track_id !== undefined && det.track_id !== null
                              ? `#${det.track_id}`
                              : "—"}
                          </td>
                          <td className="px-4 py-2.5 font-mono text-xs text-slate-300">
                            {formatBBox(det.bbox)}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>

      {/* Right 4 cols: Real-time SSE Alert Feed */}
      <aside className="lg:col-span-4">
        <div className="sticky top-28 flex h-[calc(100vh-9rem)] min-h-[480px] flex-col rounded-2xl border border-slate-800 bg-slate-900/60 p-4 shadow-lg">
          <div className="mb-3 flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <Radio className="h-4 w-4 text-emerald-400" />
                Live SSE Alert Feed
              </h3>
              <p className="text-[11px] text-slate-400">Stream: /api/alerts/stream</p>
            </div>
            <div className="flex items-center gap-1.5">
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                  displayedSseStatus === "connected"
                    ? "bg-emerald-500/15 text-emerald-300"
                    : displayedSseStatus === "paused"
                      ? "bg-slate-700 text-slate-300"
                      : displayedSseStatus === "error"
                        ? "bg-amber-500/15 text-amber-300"
                        : "bg-sky-500/15 text-sky-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    displayedSseStatus === "connected"
                      ? "animate-pulse bg-emerald-400"
                      : displayedSseStatus === "error"
                        ? "bg-amber-400"
                        : "bg-slate-400"
                  }`}
                />
                {displayedSseStatus === "connected"
                  ? "Live"
                  : displayedSseStatus === "paused"
                    ? "Paused"
                    : displayedSseStatus === "error"
                      ? "Reconnecting"
                      : "Connecting"}
              </span>
              <button
                type="button"
                onClick={() => setIsSsePaused((prev) => !prev)}
                title={isSsePaused ? "Resume stream" : "Pause stream"}
                className="rounded-md border border-slate-700 p-1.5 text-slate-300 transition hover:bg-slate-800"
              >
                {isSsePaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
              </button>
              <button
                type="button"
                onClick={() => setAlerts([])}
                title="Clear alerts"
                className="rounded-md border border-slate-700 p-1.5 text-slate-300 transition hover:bg-slate-800"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="flex-1 space-y-2.5 overflow-y-auto pr-1">
            {alerts.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center text-center text-slate-500">
                <Radio className="mb-2 h-7 w-7 text-slate-700" />
                <p className="text-xs font-medium text-slate-400">Waiting for wildlife alerts...</p>
                <p className="mt-1 max-w-[220px] text-[11px] text-slate-500">
                  Run an inference or trigger a camera event to see real-time detections stream in.
                </p>
              </div>
            ) : (
              alerts.map((alert) => {
                const style = getSpeciesStyle(alert.species);
                return (
                  <div
                    key={alert.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/80 p-3 transition hover:border-slate-700"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium ${style.badgeClass}`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${style.dotClass}`} />
                        {style.label}
                      </span>
                      <span className="font-mono text-xs font-semibold text-emerald-300">
                        {(alert.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                      <span>
                        {alert.camera_name ??
                          (alert.camera_id ? `Camera #${alert.camera_id}` : "Camera Station")}
                      </span>
                      <span className="font-mono">
                        {new Date(alert.timestamp).toLocaleTimeString()}
                      </span>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
