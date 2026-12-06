import type {
  Camera,
  CameraCount,
  CameraCreate,
  HealthStatus,
  ImageDetectResponse,
  RawBBox,
  Sighting,
  SightingsResponse,
  SpeciesCount,
  StatsSummary,
  VideoDetectResponse,
} from "@/types/api";

const DEFAULT_API_URL = "http://localhost:8000";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (!configured) {
    return DEFAULT_API_URL;
  }
  return configured.replace(/\/+$/, "");
}

export function resolveMediaUrl(pathOrUrl: string | null | undefined): string | null {
  if (!pathOrUrl) {
    return null;
  }
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) {
    return pathOrUrl;
  }
  const normalized = pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`;
  return `${getApiBaseUrl()}${normalized}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  const response = await fetch(url, {
    ...init,
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // Keep default status detail if body is not JSON
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export async function getHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/health");
}

export async function getCameras(): Promise<Camera[]> {
  return requestJson<Camera[]>("/api/cameras");
}

export async function createCamera(payload: CameraCreate): Promise<Camera> {
  return requestJson<Camera>("/api/cameras", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
}

export interface SightingsQuery {
  species?: string;
  camera_id?: number | string;
  verified?: "true" | "false" | "unreviewed" | "";
  limit?: number;
  offset?: number;
}

export async function getSightings(query: SightingsQuery = {}): Promise<SightingsResponse> {
  const params = new URLSearchParams();
  if (query.species) {
    params.set("species", query.species);
  }
  if (query.camera_id !== undefined && query.camera_id !== "") {
    params.set("camera_id", String(query.camera_id));
  }
  if (query.verified === "true" || query.verified === "false") {
    params.set("verified", query.verified);
  }
  if (query.limit !== undefined) {
    params.set("limit", String(query.limit));
  }
  if (query.offset !== undefined) {
    params.set("offset", String(query.offset));
  }

  const qs = params.toString();
  return requestJson<SightingsResponse>(`/api/sightings${qs ? `?${qs}` : ""}`);
}

export async function verifySighting(id: number, verified: boolean): Promise<Sighting> {
  return requestJson<Sighting>(`/api/sightings/${id}/verify`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ verified }),
  });
}

export async function getStatsSummary(): Promise<StatsSummary> {
  return requestJson<StatsSummary>("/api/stats/summary");
}

export async function detectImage(
  file: File,
  cameraId: number,
  conf: number,
): Promise<ImageDetectResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("camera_id", String(cameraId));
  formData.append("conf", conf.toFixed(2));

  return requestJson<ImageDetectResponse>("/api/detect/image", {
    method: "POST",
    body: formData,
  });
}

export async function detectVideo(
  file: File,
  cameraId: number,
  conf: number,
): Promise<VideoDetectResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("camera_id", String(cameraId));
  formData.append("conf", conf.toFixed(2));

  return requestJson<VideoDetectResponse>("/api/detect/video", {
    method: "POST",
    body: formData,
  });
}

export function getAlertsStreamUrl(): string {
  return `${getApiBaseUrl()}/api/alerts/stream`;
}

export function normalizeSpeciesStats(bySpecies: StatsSummary["by_species"]): SpeciesCount[] {
  if (Array.isArray(bySpecies)) {
    return bySpecies
      .map((item) => ({ species: item.species, count: item.count }))
      .sort((a, b) => b.count - a.count);
  }
  return Object.entries(bySpecies)
    .map(([species, count]) => ({ species, count }))
    .sort((a, b) => b.count - a.count);
}

export function normalizeCameraStats(byCamera: StatsSummary["by_camera"]): CameraCount[] {
  if (Array.isArray(byCamera)) {
    return byCamera
      .map((item) => ({
        camera_name: item.camera_name ?? item.name ?? `Camera #${item.camera_id ?? "?"}`,
        count: item.count,
      }))
      .sort((a, b) => b.count - a.count);
  }
  return Object.entries(byCamera)
    .map(([camera_name, count]) => ({ camera_name, count }))
    .sort((a, b) => b.count - a.count);
}

export function formatBBox(bbox: RawBBox | null | undefined): string {
  if (!bbox) {
    return "—";
  }
  if (Array.isArray(bbox)) {
    if (bbox.length < 4) {
      return "—";
    }
    const [x1, y1, x2, y2] = bbox;
    return `[${Math.round(x1 ?? 0)}, ${Math.round(y1 ?? 0)}, ${Math.round(x2 ?? 0)}, ${Math.round(y2 ?? 0)}]`;
  }
  return `[${Math.round(bbox.x1)}, ${Math.round(bbox.y1)}, ${Math.round(bbox.x2)}, ${Math.round(bbox.y2)}]`;
}
