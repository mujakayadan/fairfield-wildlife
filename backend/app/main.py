"""FastAPI application entrypoint and route handlers."""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.db import Database
from app.detector import WildlifeDetector, build_detector
from app.events import AlertBroadcaster
from app.logging_config import configure_logging, get_logger
from app.pipeline import run_image_pipeline, run_video_pipeline
from app.schemas import (
    CameraCreate,
    CameraOut,
    HealthResponse,
    ImageDetectResponse,
    SightingListResponse,
    SightingOut,
    SightingVerifyRequest,
    StatsSummaryResponse,
    VideoDetectResponse,
)

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    resolved_settings.media_dir.mkdir(parents=True, exist_ok=True)
    (resolved_settings.media_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (resolved_settings.media_dir / "clips").mkdir(parents=True, exist_ok=True)

    db = Database(resolved_settings.db_path)
    broadcaster = AlertBroadcaster()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        await db.initialize()
        detector = build_detector(resolved_settings)
        application.state.settings = resolved_settings
        application.state.db = db
        application.state.detector = detector
        application.state.broadcaster = broadcaster
        logger.info(
            "Backend startup complete",
            extra={
                "extra_fields": {
                    "detector_backend": detector.backend_name,
                    "model_loaded": detector.model_loaded,
                }
            },
        )
        yield
        logger.info("Backend shutdown complete")

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount(
        "/media",
        StaticFiles(directory=str(resolved_settings.media_dir)),
        name="media",
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        detector: WildlifeDetector = request.app.state.detector
        return HealthResponse(
            status="ok" if detector.model_loaded else "degraded",
            model_loaded=detector.model_loaded,
            detector_backend=detector.backend_name,
        )

    @app.get("/api/cameras", response_model=list[CameraOut], tags=["cameras"])
    async def list_cameras(request: Request) -> list[CameraOut]:
        database: Database = request.app.state.db
        return await database.list_cameras()

    @app.post(
        "/api/cameras",
        response_model=CameraOut,
        status_code=status.HTTP_201_CREATED,
        tags=["cameras"],
    )
    async def create_camera(payload: CameraCreate, request: Request) -> CameraOut:
        database: Database = request.app.state.db
        try:
            return await database.create_camera(payload)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Camera '{payload.name}' already exists",
            ) from exc

    @app.get("/api/sightings", response_model=SightingListResponse, tags=["sightings"])
    async def list_sightings(
        request: Request,
        species: str | None = Query(default=None),
        camera_id: int | None = Query(default=None, ge=1),
        verified: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> SightingListResponse:
        database: Database = request.app.state.db
        verified_filter = _parse_verified_filter(verified)
        return await database.list_sightings(
            species=species or None,
            camera_id=camera_id,
            verified=verified_filter,
            limit=limit,
            offset=offset,
        )

    @app.patch(
        "/api/sightings/{sighting_id}/verify",
        response_model=SightingOut,
        tags=["sightings"],
    )
    async def verify_sighting(
        sighting_id: int,
        payload: SightingVerifyRequest,
        request: Request,
    ) -> SightingOut:
        database: Database = request.app.state.db
        updated = await database.verify_sighting(sighting_id, payload.verified)
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Sighting {sighting_id} not found",
            )
        return updated

    @app.get("/api/stats/summary", response_model=StatsSummaryResponse, tags=["stats"])
    async def stats_summary(request: Request) -> StatsSummaryResponse:
        database: Database = request.app.state.db
        return await database.get_stats_summary()

    @app.post("/api/detect/image", response_model=ImageDetectResponse, tags=["detect"])
    async def detect_image(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        camera_id: Annotated[int, Form(ge=1)] = 1,
        conf: Annotated[float | None, Form(ge=0.05, le=0.99)] = None,
    ) -> ImageDetectResponse:
        database: Database = request.app.state.db
        detector: WildlifeDetector = request.app.state.detector
        app_settings: Settings = request.app.state.settings
        alert_bus: AlertBroadcaster = request.app.state.broadcaster

        camera = await database.get_camera(camera_id)
        if camera is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Camera {camera_id} not found",
            )

        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty",
            )

        threshold = conf if conf is not None else app_settings.default_conf
        try:
            result = await asyncio.to_thread(run_image_pipeline, image_bytes, detector, threshold)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        snapshot_name = f"{uuid.uuid4().hex}.jpg"
        snapshot_path = app_settings.media_dir / "snapshots" / snapshot_name
        await asyncio.to_thread(cv2.imwrite, str(snapshot_path), result.annotated_bgr)
        snapshot_url = f"/media/snapshots/{snapshot_name}"

        enriched_detections = []
        for item in result.detections:
            sighting = await database.insert_sighting(
                camera_id=camera_id,
                species=item.species,
                confidence=item.confidence,
                bbox_x1=item.bbox.x1,
                bbox_y1=item.bbox.y1,
                bbox_x2=item.bbox.x2,
                bbox_y2=item.bbox.y2,
                track_id=None,
                media_url=snapshot_url,
                media_type="image",
            )
            enriched_detections.append(
                item.model_copy(update={"sighting_id": sighting.id})
            )
            await alert_bus.publish(sighting.model_dump())

        return ImageDetectResponse(
            detections=enriched_detections,
            inference_ms=result.inference_ms,
            snapshot_url=snapshot_url,
        )

    @app.post("/api/detect/video", response_model=VideoDetectResponse, tags=["detect"])
    async def detect_video(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        camera_id: Annotated[int, Form(ge=1)] = 1,
        conf: Annotated[float | None, Form(ge=0.05, le=0.99)] = None,
    ) -> VideoDetectResponse:
        database: Database = request.app.state.db
        detector: WildlifeDetector = request.app.state.detector
        app_settings: Settings = request.app.state.settings
        alert_bus: AlertBroadcaster = request.app.state.broadcaster

        camera = await database.get_camera(camera_id)
        if camera is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Camera {camera_id} not found",
            )

        video_bytes = await file.read()
        if not video_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty",
            )

        threshold = conf if conf is not None else app_settings.default_conf
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        clip_name = f"{uuid.uuid4().hex}.mp4"
        clip_path = app_settings.media_dir / "clips" / clip_name

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = Path(tmp.name)

        try:
            result = await asyncio.to_thread(
                run_video_pipeline, tmp_path, clip_path, detector, threshold
            )
        except ValueError as exc:
            clip_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        clip_url = f"/media/clips/{clip_name}"
        enriched_detections = []
        for item in result.detections:
            sighting = await database.insert_sighting(
                camera_id=camera_id,
                species=item.species,
                confidence=item.confidence,
                bbox_x1=item.bbox.x1,
                bbox_y1=item.bbox.y1,
                bbox_x2=item.bbox.x2,
                bbox_y2=item.bbox.y2,
                track_id=item.track_id,
                media_url=clip_url,
                media_type="video",
            )
            enriched_detections.append(
                item.model_copy(update={"sighting_id": sighting.id})
            )
            await alert_bus.publish(sighting.model_dump())

        return VideoDetectResponse(
            detections=enriched_detections,
            unique_tracks=result.unique_tracks,
            frames_processed=result.frames_processed,
            inference_ms=result.inference_ms,
            clip_url=clip_url,
        )

    @app.get("/api/alerts/stream", tags=["alerts"])
    async def stream_alerts(request: Request) -> StreamingResponse:
        alert_bus: AlertBroadcaster = request.app.state.broadcaster
        return StreamingResponse(
            alert_bus.subscribe(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def _parse_verified_filter(
    raw: str | None,
) -> Literal["true", "false", "unreviewed"] | None:
    if raw is None or raw == "" or raw == "all":
        return None
    normalized = raw.strip().lower()
    if normalized in ("true", "1", "verified"):
        return "true"
    if normalized in ("false", "0", "rejected"):
        return "false"
    if normalized in ("unreviewed", "null", "none"):
        return "unreviewed"
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=f"Invalid verified filter '{raw}'. Expected true, false, or unreviewed.",
    )


app = create_app()
