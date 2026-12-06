"""Async SQLite persistence layer using parameterized queries only."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import aiosqlite

from app.logging_config import get_logger
from app.schemas import (
    CameraCreate,
    CameraOut,
    SightingListResponse,
    SightingOut,
    StatsSummaryResponse,
)

logger = get_logger(__name__)

SEED_CAMERAS: tuple[tuple[str, str, float, float, str], ...] = (
    ("Waterworks Park", "Fairfield, IA", 41.0156, -91.9585, "active"),
    ("Jefferson County Park", "Fairfield, IA", 40.9964, -91.9692, "active"),
    ("Chautauqua Park", "Fairfield, IA", 41.0089, -91.9467, "active"),
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    location_name TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER NOT NULL,
    species TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    track_id INTEGER,
    media_url TEXT,
    media_type TEXT NOT NULL DEFAULT 'image',
    verified INTEGER,
    detected_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sightings_species ON sightings(species);
CREATE INDEX IF NOT EXISTS idx_sightings_camera_id ON sightings(camera_id);
CREATE INDEX IF NOT EXISTS idx_sightings_verified ON sightings(verified);
CREATE INDEX IF NOT EXISTS idx_sightings_detected_at ON sightings(detected_at DESC);
"""


class Database:
    """Async SQLite database wrapper."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Open a configured SQLite connection with foreign keys enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            await conn.close()

    async def initialize(self) -> None:
        """Create tables and seed the 3 real Fairfield, IA camera stations."""
        async with self.connect() as conn:
            await conn.executescript(SCHEMA_SQL)
            for name, location_name, lat, lon, status in SEED_CAMERAS:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO cameras
                        (name, location_name, latitude, longitude, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (name, location_name, lat, lon, status),
                )
            await conn.commit()
        logger.info("Database initialized", extra={"extra_fields": {"db_path": str(self.db_path)}})

    async def list_cameras(self) -> list[CameraOut]:
        """Return all registered camera stations ordered by id."""
        async with self.connect() as conn:
            cursor = await conn.execute(
                """
                SELECT id, name, location_name, latitude, longitude, status, created_at
                FROM cameras
                ORDER BY id ASC
                """
            )
            rows = await cursor.fetchall()
            return [
                CameraOut(
                    id=int(row["id"]),
                    name=str(row["name"]),
                    location_name=str(row["location_name"]),
                    latitude=float(row["latitude"]),
                    longitude=float(row["longitude"]),
                    status=str(row["status"]),
                    created_at=str(row["created_at"]),
                )
                for row in rows
            ]

    async def get_camera(self, camera_id: int) -> CameraOut | None:
        """Return a camera by ID, or None if not found."""
        async with self.connect() as conn:
            cursor = await conn.execute(
                """
                SELECT id, name, location_name, latitude, longitude, status, created_at
                FROM cameras
                WHERE id = ?
                """,
                (camera_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            return CameraOut(
                id=int(row["id"]),
                name=str(row["name"]),
                location_name=str(row["location_name"]),
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                status=str(row["status"]),
                created_at=str(row["created_at"]),
            )

    async def create_camera(self, payload: CameraCreate) -> CameraOut:
        """Insert a new camera station and return the created record."""
        async with self.connect() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO cameras (name, location_name, latitude, longitude, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    payload.name,
                    payload.location_name,
                    payload.latitude,
                    payload.longitude,
                    payload.status,
                ),
            )
            await conn.commit()
            camera_id = cursor.lastrowid
            if camera_id is None:
                raise RuntimeError("Failed to obtain inserted camera ID")
        created = await self.get_camera(camera_id)
        if created is None:
            raise RuntimeError("Inserted camera could not be reloaded")
        return created

    async def insert_sighting(
        self,
        *,
        camera_id: int,
        species: str,
        confidence: float,
        bbox_x1: float,
        bbox_y1: float,
        bbox_x2: float,
        bbox_y2: float,
        track_id: int | None,
        media_url: str | None,
        media_type: Literal["image", "video"],
    ) -> SightingOut:
        """Persist a single wildlife sighting and return the stored record."""
        async with self.connect() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO sightings (
                    camera_id, species, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    track_id, media_url, media_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    species,
                    confidence,
                    bbox_x1,
                    bbox_y1,
                    bbox_x2,
                    bbox_y2,
                    track_id,
                    media_url,
                    media_type,
                ),
            )
            await conn.commit()
            sighting_id = cursor.lastrowid
            if sighting_id is None:
                raise RuntimeError("Failed to obtain inserted sighting ID")

            fetch = await conn.execute(
                """
                SELECT s.id, s.camera_id, c.name AS camera_name, s.species, s.confidence,
                       s.bbox_x1, s.bbox_y1, s.bbox_x2, s.bbox_y2,
                       s.track_id, s.media_url, s.media_type, s.verified, s.detected_at
                FROM sightings s
                JOIN cameras c ON c.id = s.camera_id
                WHERE s.id = ?
                """,
                (sighting_id,),
            )
            row = await fetch.fetchone()
            if row is None:
                raise RuntimeError("Inserted sighting could not be reloaded")
            return _row_to_sighting(row)

    async def list_sightings(
        self,
        *,
        species: str | None = None,
        camera_id: int | None = None,
        verified: Literal["true", "false", "unreviewed"] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> SightingListResponse:
        """Query sightings with optional filters and pagination."""
        clauses: list[str] = []
        params: list[object] = []

        if species is not None:
            clauses.append("s.species = ?")
            params.append(species)
        if camera_id is not None:
            clauses.append("s.camera_id = ?")
            params.append(camera_id)
        if verified == "true":
            clauses.append("s.verified = 1")
        elif verified == "false":
            clauses.append("s.verified = 0")
        elif verified == "unreviewed":
            clauses.append("s.verified IS NULL")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        async with self.connect() as conn:
            count_cursor = await conn.execute(
                f"SELECT COUNT(*) AS cnt FROM sightings s {where_sql}",
                tuple(params),
            )
            count_row = await count_cursor.fetchone()
            total = int(count_row["cnt"]) if count_row is not None else 0

            query_params = [*params, limit, offset]
            rows_cursor = await conn.execute(
                f"""
                SELECT s.id, s.camera_id, c.name AS camera_name, s.species, s.confidence,
                       s.bbox_x1, s.bbox_y1, s.bbox_x2, s.bbox_y2,
                       s.track_id, s.media_url, s.media_type, s.verified, s.detected_at
                FROM sightings s
                JOIN cameras c ON c.id = s.camera_id
                {where_sql}
                ORDER BY s.id DESC
                LIMIT ? OFFSET ?
                """,
                tuple(query_params),
            )
            rows = await rows_cursor.fetchall()
            return SightingListResponse(
                items=[_row_to_sighting(row) for row in rows],
                total=total,
            )

    async def verify_sighting(self, sighting_id: int, verified: bool) -> SightingOut | None:
        """Update human-in-the-loop verification status of a sighting."""
        async with self.connect() as conn:
            cursor = await conn.execute(
                "UPDATE sightings SET verified = ? WHERE id = ?",
                (1 if verified else 0, sighting_id),
            )
            await conn.commit()
            if cursor.rowcount == 0:
                return None

            fetch = await conn.execute(
                """
                SELECT s.id, s.camera_id, c.name AS camera_name, s.species, s.confidence,
                       s.bbox_x1, s.bbox_y1, s.bbox_x2, s.bbox_y2,
                       s.track_id, s.media_url, s.media_type, s.verified, s.detected_at
                FROM sightings s
                JOIN cameras c ON c.id = s.camera_id
                WHERE s.id = ?
                """,
                (sighting_id,),
            )
            row = await fetch.fetchone()
            return _row_to_sighting(row) if row is not None else None

    async def get_stats_summary(self) -> StatsSummaryResponse:
        """Return aggregated sighting counts by verification, species, and camera."""
        async with self.connect() as conn:
            totals_cursor = await conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sightings,
                    COALESCE(SUM(CASE WHEN verified = 1 THEN 1 ELSE 0 END), 0) AS verified_count,
                    COALESCE(SUM(CASE WHEN verified = 0 THEN 1 ELSE 0 END), 0) AS rejected_count,
                    COALESCE(SUM(CASE WHEN verified IS NULL THEN 1 ELSE 0 END), 0)
                        AS unreviewed_count
                FROM sightings
                """
            )
            totals_row = await totals_cursor.fetchone()

            species_cursor = await conn.execute(
                """
                SELECT species, COUNT(*) AS cnt
                FROM sightings
                GROUP BY species
                ORDER BY cnt DESC, species ASC
                """
            )
            species_rows = await species_cursor.fetchall()

            camera_cursor = await conn.execute(
                """
                SELECT c.name AS camera_name, COUNT(s.id) AS cnt
                FROM cameras c
                LEFT JOIN sightings s ON s.camera_id = c.id
                GROUP BY c.id, c.name
                ORDER BY c.id ASC
                """
            )
            camera_rows = await camera_cursor.fetchall()

        return StatsSummaryResponse(
            total_sightings=int(totals_row["total_sightings"]) if totals_row else 0,
            verified_count=int(totals_row["verified_count"]) if totals_row else 0,
            rejected_count=int(totals_row["rejected_count"]) if totals_row else 0,
            unreviewed_count=int(totals_row["unreviewed_count"]) if totals_row else 0,
            by_species={str(r["species"]): int(r["cnt"]) for r in species_rows},
            by_camera={str(r["camera_name"]): int(r["cnt"]) for r in camera_rows},
        )


def _row_to_sighting(row: aiosqlite.Row) -> SightingOut:
    raw_verified = row["verified"]
    verified: bool | None = None if raw_verified is None else bool(raw_verified)
    media_type_raw = str(row["media_type"])
    media_type: Literal["image", "video"] = "video" if media_type_raw == "video" else "image"
    return SightingOut(
        id=int(row["id"]),
        camera_id=int(row["camera_id"]),
        camera_name=str(row["camera_name"]),
        species=str(row["species"]),
        confidence=float(row["confidence"]),
        bbox_x1=float(row["bbox_x1"]),
        bbox_y1=float(row["bbox_y1"]),
        bbox_x2=float(row["bbox_x2"]),
        bbox_y2=float(row["bbox_y2"]),
        track_id=int(row["track_id"]) if row["track_id"] is not None else None,
        media_url=str(row["media_url"]) if row["media_url"] is not None else None,
        media_type=media_type,
        verified=verified,
        detected_at=str(row["detected_at"]),
    )
