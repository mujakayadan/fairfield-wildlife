export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  detector_backend: string;
}

export interface Camera {
  id: number;
  name: string;
  location: string;
  latitude?: number | null;
  longitude?: number | null;
  status?: string;
  created_at?: string;
}

export interface CameraCreate {
  name: string;
  location: string;
  latitude?: number | null;
  longitude?: number | null;
}

export interface BBoxObject {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export type RawBBox = number[] | BBoxObject;

export interface DetectionItem {
  species: string;
  confidence: number;
  bbox?: RawBBox | null;
  track_id?: number | null;
}

export interface ImageDetectResponse {
  detections: DetectionItem[];
  inference_ms: number;
  snapshot_url: string | null;
}

export interface VideoDetectResponse {
  detections: DetectionItem[];
  unique_tracks: number;
  frames_processed: number;
  inference_ms: number;
  clip_url: string | null;
}

export interface Sighting {
  id: number;
  camera_id: number;
  camera_name?: string | null;
  species: string;
  confidence: number;
  bbox?: RawBBox | null;
  bbox_json?: string | null;
  media_url?: string | null;
  snapshot_url?: string | null;
  verified: boolean | null;
  created_at: string;
}

export interface SightingsResponse {
  items: Sighting[];
  total: number;
}

export interface SpeciesCount {
  species: string;
  count: number;
}

export interface CameraCount {
  camera_name: string;
  count: number;
}

export interface StatsSummary {
  total_sightings: number;
  verified_count: number;
  rejected_count: number;
  unreviewed_count: number;
  by_species: Record<string, number> | Array<{ species: string; count: number }>;
  by_camera:
    | Record<string, number>
    | Array<{ camera_id?: number; camera_name?: string; name?: string; count: number }>;
}

export interface AlertEvent {
  id: string;
  species: string;
  confidence: number;
  camera_id?: number | null;
  camera_name?: string | null;
  timestamp: string;
  media_url?: string | null;
  track_id?: number | null;
}

export const WILDLIFE_SPECIES = [
  "bobcat",
  "deer",
  "opossum",
  "raccoon",
  "squirrel",
] as const;

export type WildlifeSpecies = (typeof WILDLIFE_SPECIES)[number];
