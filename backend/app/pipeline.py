"""Supervision-powered image annotation and ByteTrack video processing pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import supervision as sv

from app.detector import WildlifeDetector
from app.schemas import BoundingBox, DetectionItem


@dataclass(frozen=True)
class ImagePipelineResult:
    """Output of single-image detection and annotation."""

    detections: list[DetectionItem]
    annotated_bgr: npt.NDArray[np.uint8]
    inference_ms: float


@dataclass(frozen=True)
class VideoPipelineResult:
    """Output of video ByteTrack detection and clip annotation."""

    detections: list[DetectionItem]
    unique_tracks: int
    frames_processed: int
    inference_ms: float


def annotate_frame(
    frame_bgr: npt.NDArray[np.uint8],
    detections: sv.Detections,
    class_names: tuple[str, ...],
    include_track_id: bool = False,
) -> npt.NDArray[np.uint8]:
    """Annotate bounding boxes and species labels using Supervision."""
    if len(detections) == 0:
        return frame_bgr.copy()

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=4)

    labels: list[str] = []
    class_ids = (
        detections.class_id
        if detections.class_id is not None
        else np.zeros(len(detections), dtype=int)
    )
    confs = (
        detections.confidence
        if detections.confidence is not None
        else np.ones(len(detections), dtype=float)
    )
    tracker_ids = detections.tracker_id

    for idx in range(len(detections)):
        cid = int(class_ids[idx])
        species = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        conf_val = float(confs[idx])
        if include_track_id and tracker_ids is not None and tracker_ids[idx] is not None:
            labels.append(f"#{int(tracker_ids[idx])} {species} {conf_val:.2f}")
        else:
            labels.append(f"{species} {conf_val:.2f}")

    annotated = box_annotator.annotate(scene=frame_bgr.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    return np.asarray(annotated, dtype=np.uint8)


def detections_to_items(
    detections: sv.Detections,
    class_names: tuple[str, ...],
) -> list[DetectionItem]:
    """Convert Supervision Detections to API DetectionItem models."""
    if len(detections) == 0:
        return []

    items: list[DetectionItem] = []
    class_ids = (
        detections.class_id
        if detections.class_id is not None
        else np.zeros(len(detections), dtype=int)
    )
    confs = (
        detections.confidence
        if detections.confidence is not None
        else np.ones(len(detections), dtype=float)
    )
    tracker_ids = detections.tracker_id

    for idx in range(len(detections)):
        x1, y1, x2, y2 = (float(v) for v in detections.xyxy[idx])
        cid = int(class_ids[idx])
        species = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        has_tid = tracker_ids is not None and tracker_ids[idx] is not None
        tid = int(tracker_ids[idx]) if has_tid and tracker_ids is not None else None
        items.append(
            DetectionItem(
                species=species,
                confidence=round(float(confs[idx]), 4),
                bbox=BoundingBox(
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x2, 2),
                    y2=round(y2, 2),
                ),
                track_id=tid,
            )
        )
    return items


def run_image_pipeline(
    image_bytes: bytes,
    detector: WildlifeDetector,
    conf: float,
) -> ImagePipelineResult:
    """Decode image bytes, run detection, and annotate bounding boxes."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise ValueError("Invalid or unsupported image file")

    frame_uint8 = np.asarray(frame_bgr, dtype=np.uint8)
    start = time.perf_counter()
    detections = detector.detect(frame_uint8, conf=conf)
    inference_ms = (time.perf_counter() - start) * 1000.0

    annotated = annotate_frame(frame_uint8, detections, detector.class_names)
    items = detections_to_items(detections, detector.class_names)
    return ImagePipelineResult(
        detections=items,
        annotated_bgr=annotated,
        inference_ms=round(inference_ms, 2),
    )


def run_video_pipeline(
    input_path: Path,
    output_path: Path,
    detector: WildlifeDetector,
    conf: float,
) -> VideoPipelineResult:
    """Run frame-by-frame detection + ByteTrack deduplication and save annotated clip."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video stream has invalid dimensions")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    tracker = sv.ByteTrack(frame_rate=int(round(fps)))
    best_by_track: dict[int, DetectionItem] = {}
    untracked_detections: list[DetectionItem] = []
    frames_processed = 0
    total_inference_ms = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_processed += 1
            frame_uint8 = np.asarray(frame, dtype=np.uint8)

            start = time.perf_counter()
            raw_detections = detector.detect(frame_uint8, conf=conf)
            total_inference_ms += (time.perf_counter() - start) * 1000.0

            tracked = tracker.update_with_detections(raw_detections)
            annotated = annotate_frame(
                frame_uint8,
                tracked,
                detector.class_names,
                include_track_id=True,
            )
            writer.write(annotated)

            for item in detections_to_items(tracked, detector.class_names):
                if item.track_id is not None:
                    existing = best_by_track.get(item.track_id)
                    if existing is None or item.confidence > existing.confidence:
                        best_by_track[item.track_id] = item
                else:
                    untracked_detections.append(item)
    finally:
        cap.release()
        writer.release()

    if frames_processed == 0:
        raise ValueError("Uploaded video contains zero readable frames")

    deduplicated = list(best_by_track.values())
    if not deduplicated and untracked_detections:
        deduplicated = untracked_detections[:1]

    return VideoPipelineResult(
        detections=deduplicated,
        unique_tracks=len(best_by_track),
        frames_processed=frames_processed,
        inference_ms=round(total_inference_ms, 2),
    )
