"""Comprehensive API and pipeline tests using FastAPI TestClient and MockDetector."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.events import AlertBroadcaster
from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Create a TestClient backed by an isolated SQLite DB, media dir, and MockDetector."""
    settings = Settings(
        db_path=tmp_path / "test_wildlife.db",
        media_dir=tmp_path / "media",
        detector_backend="mock",
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def _make_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), color=(34, 85, 51))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_mp4_bytes(tmp_path: Path, frames: int = 6, width: int = 320, height: int = 240) -> bytes:
    video_path = tmp_path / "synthetic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (width, height))
    for i in range(frames):
        frame = np.full((height, width, 3), fill_value=(20 + i * 5, 60, 40), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path.read_bytes()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {
        "status": "ok",
        "model_loaded": True,
        "detector_backend": "mock",
    }


def test_seeded_fairfield_cameras_and_create(client: TestClient) -> None:
    resp = client.get("/api/cameras")
    assert resp.status_code == 200
    cameras = resp.json()
    names = [c["name"] for c in cameras]
    assert names == ["Waterworks Park", "Jefferson County Park", "Chautauqua Park"]
    assert all(c["location_name"] == "Fairfield, IA" for c in cameras)

    create_resp = client.post(
        "/api/cameras",
        json={
            "name": "Maasdam Barns Trail",
            "location_name": "Fairfield, IA",
            "latitude": 40.9912,
            "longitude": -91.9651,
            "status": "active",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["name"] == "Maasdam Barns Trail"
    assert created["id"] == 4

    dup_resp = client.post(
        "/api/cameras",
        json={
            "name": "Waterworks Park",
            "location_name": "Fairfield, IA",
            "latitude": 41.0156,
            "longitude": -91.9585,
        },
    )
    assert dup_resp.status_code == 409


def test_detect_image_persists_sightings_and_serves_media(client: TestClient) -> None:
    jpeg_bytes = _make_jpeg_bytes()
    resp = client.post(
        "/api/detect/image",
        data={"camera_id": "1", "conf": "0.5"},
        files={"file": ("trail.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["inference_ms"] >= 0.0
    assert body["snapshot_url"].startswith("/media/snapshots/")
    assert len(body["detections"]) == 2
    species_list = [d["species"] for d in body["detections"]]
    assert species_list == ["deer", "raccoon"]
    assert all(d["sighting_id"] is not None for d in body["detections"])

    media_resp = client.get(body["snapshot_url"])
    assert media_resp.status_code == 200
    assert media_resp.headers["content-type"].startswith("image/jpeg")

    high_conf_resp = client.post(
        "/api/detect/image",
        data={"camera_id": "2", "conf": "0.8"},
        files={"file": ("trail_hi.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert high_conf_resp.status_code == 200
    assert [d["species"] for d in high_conf_resp.json()["detections"]] == ["deer"]


def test_detect_image_validation_errors(client: TestClient) -> None:
    bad_cam = client.post(
        "/api/detect/image",
        data={"camera_id": "999", "conf": "0.5"},
        files={"file": ("trail.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert bad_cam.status_code == 404

    bad_img = client.post(
        "/api/detect/image",
        data={"camera_id": "1", "conf": "0.5"},
        files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad_img.status_code == 400


def test_detect_video_with_bytetrack_and_media_serving(
    client: TestClient, tmp_path: Path
) -> None:
    mp4_bytes = _make_mp4_bytes(tmp_path, frames=6)
    resp = client.post(
        "/api/detect/video",
        data={"camera_id": "3", "conf": "0.5"},
        files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["frames_processed"] == 6
    assert body["unique_tracks"] >= 2
    assert len(body["detections"]) == body["unique_tracks"]
    assert body["clip_url"].startswith("/media/clips/")

    clip_resp = client.get(body["clip_url"])
    assert clip_resp.status_code == 200
    assert len(clip_resp.content) > 0


def test_sightings_filters_verify_and_stats_summary(client: TestClient) -> None:
    jpeg_bytes = _make_jpeg_bytes()
    client.post(
        "/api/detect/image",
        data={"camera_id": "1", "conf": "0.5"},
        files={"file": ("cam1.jpg", jpeg_bytes, "image/jpeg")},
    )
    client.post(
        "/api/detect/image",
        data={"camera_id": "2", "conf": "0.8"},
        files={"file": ("cam2.jpg", jpeg_bytes, "image/jpeg")},
    )

    all_resp = client.get("/api/sightings")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 3

    deer_resp = client.get("/api/sightings", params={"species": "deer"})
    assert deer_resp.status_code == 200
    assert deer_resp.json()["total"] == 2

    cam1_resp = client.get("/api/sightings", params={"camera_id": 1, "limit": 1, "offset": 1})
    assert cam1_resp.status_code == 200
    assert cam1_resp.json()["total"] == 2
    assert len(cam1_resp.json()["items"]) == 1

    first_id = all_resp.json()["items"][0]["id"]
    second_id = all_resp.json()["items"][1]["id"]

    verify_true = client.patch(f"/api/sightings/{first_id}/verify", json={"verified": True})
    assert verify_true.status_code == 200
    assert verify_true.json()["verified"] is True

    verify_false = client.patch(f"/api/sightings/{second_id}/verify", json={"verified": False})
    assert verify_false.status_code == 200
    assert verify_false.json()["verified"] is False

    missing_verify = client.patch("/api/sightings/99999/verify", json={"verified": True})
    assert missing_verify.status_code == 404

    verified_only = client.get("/api/sightings", params={"verified": "true"})
    assert verified_only.json()["total"] == 1

    unreviewed_only = client.get("/api/sightings", params={"verified": "unreviewed"})
    assert unreviewed_only.json()["total"] == 1

    stats_resp = client.get("/api/stats/summary")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_sightings"] == 3
    assert stats["verified_count"] == 1
    assert stats["rejected_count"] == 1
    assert stats["unreviewed_count"] == 1
    assert stats["by_species"] == {"deer": 2, "raccoon": 1}
    assert stats["by_camera"]["Waterworks Park"] == 2
    assert stats["by_camera"]["Jefferson County Park"] == 1
    assert stats["by_camera"]["Chautauqua Park"] == 0


@pytest.mark.asyncio
async def test_alert_broadcaster_emits_sse_events() -> None:
    broadcaster = AlertBroadcaster()
    stream = broadcaster.subscribe()

    first_chunk = await anext(stream)
    assert first_chunk == ": connected\n\n"

    await broadcaster.publish({"id": 42, "species": "bobcat", "camera_name": "Waterworks Park"})
    event_chunk = await asyncio.wait_for(anext(stream), timeout=2.0)
    assert event_chunk.startswith("event: sighting\ndata: ")
    payload = json.loads(event_chunk.split("data: ", 1)[1].strip())
    assert payload["species"] == "bobcat"
    assert payload["id"] == 42

    await stream.aclose()
