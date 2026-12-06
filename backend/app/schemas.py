"""Pydantic v2 request and response schemas."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    detector_backend: str


class CameraCreate(BaseModel):
    """Payload to register a new Fairfield, IA camera station."""

    name: str = Field(min_length=1, max_length=120)
    location_name: str = Field(default="Fairfield, IA", min_length=1, max_length=160)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    status: Literal["active", "inactive", "maintenance"] = "active"


class CameraOut(BaseModel):
    """Camera station record."""

    id: int
    name: str
    location_name: str
    latitude: float
    longitude: float
    status: str
    created_at: str


class BoundingBox(BaseModel):
    """Pixel-space bounding box [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    """Single wildlife detection returned by inference endpoints."""

    species: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = None
    sighting_id: int | None = None


class SightingOut(BaseModel):
    """Persisted wildlife sighting record."""

    id: int
    camera_id: int
    camera_name: str
    species: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    track_id: int | None = None
    media_url: str | None = None
    media_type: Literal["image", "video"]
    verified: bool | None = None
    detected_at: str


class SightingListResponse(BaseModel):
    """Paginated sightings list."""

    items: list[SightingOut]
    total: int


class SightingVerifyRequest(BaseModel):
    """Human-in-the-loop verification payload."""

    verified: bool


class StatsSummaryResponse(BaseModel):
    """Aggregated surveillance statistics."""

    total_sightings: int
    verified_count: int
    rejected_count: int
    unreviewed_count: int
    by_species: dict[str, int]
    by_camera: dict[str, int]


class ImageDetectResponse(BaseModel):
    """Response from POST /api/detect/image."""

    detections: list[DetectionItem]
    inference_ms: float
    snapshot_url: str | None = None


class VideoDetectResponse(BaseModel):
    """Response from POST /api/detect/video."""

    detections: list[DetectionItem]
    unique_tracks: int
    frames_processed: int
    inference_ms: float
    clip_url: str | None = None
