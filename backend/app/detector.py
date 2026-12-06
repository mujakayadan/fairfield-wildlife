"""Wildlife object detector implementations (ONNX Runtime YOLOv8 and Mock)."""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import supervision as sv

from app.config import SPECIES_CLASSES, Settings
from app.logging_config import get_logger

logger = get_logger(__name__)


class WildlifeDetector(Protocol):
    """Protocol for wildlife object detectors."""

    backend_name: str
    model_loaded: bool
    class_names: tuple[str, ...]

    def detect(self, frame_bgr: npt.NDArray[np.uint8], conf: float) -> sv.Detections:
        """Run object detection on a BGR image and return Supervision Detections."""
        ...


class MockDetector:
    """Fast deterministic detector for offline tests and fallback environments."""

    backend_name = "mock"
    model_loaded = True
    class_names = SPECIES_CLASSES

    def detect(self, frame_bgr: npt.NDArray[np.uint8], conf: float) -> sv.Detections:
        height, width = frame_bgr.shape[:2]
        if height < 4 or width < 4:
            return sv.Detections.empty()

        # Deterministic detections scaled to frame dimensions
        candidates: list[tuple[list[float], float, int]] = [
            ([width * 0.15, height * 0.2, width * 0.55, height * 0.75], 0.91, 1),  # deer
            ([width * 0.6, height * 0.45, width * 0.88, height * 0.82], 0.68, 3),  # raccoon
        ]
        filtered = [c for c in candidates if c[1] >= conf]
        if not filtered:
            return sv.Detections.empty()

        xyxy = np.array([c[0] for c in filtered], dtype=np.float32)
        confidence = np.array([c[1] for c in filtered], dtype=np.float32)
        class_id = np.array([c[2] for c in filtered], dtype=np.int64)
        return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


class OnnxYoloDetector:
    """YOLOv8 ONNX Runtime detector supporting D:\\Codes\\wildlife\\FWSA\\models\\best.onnx."""

    backend_name = "onnx"

    def __init__(
        self,
        model_path: Path,
        iou_threshold: float = 0.45,
        input_size: int = 800,
    ) -> None:
        self.model_path = model_path
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.class_names = self._load_class_names()
        self.model_loaded = True
        logger.info(
            "Loaded ONNX wildlife detector",
            extra={
                "extra_fields": {
                    "model_path": str(model_path),
                    "classes": list(self.class_names),
                    "input_size": self.input_size,
                }
            },
        )

    def _load_class_names(self) -> tuple[str, ...]:
        meta = self.session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return tuple(str(parsed[idx]) for idx in sorted(parsed.keys()))
            except (ValueError, SyntaxError, KeyError):
                logger.warning("Failed to parse ONNX metadata class names; using defaults")
        return SPECIES_CLASSES

    def _preprocess(
        self, frame_bgr: npt.NDArray[np.uint8]
    ) -> tuple[npt.NDArray[np.float32], float, tuple[float, float]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(self.input_size / orig_w, self.input_size / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (self.input_size - new_w) / 2.0
        pad_h = (self.input_size - new_h) / 2.0

        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        chw = np.transpose(tensor, (2, 0, 1))
        batched = np.expand_dims(chw, axis=0)
        return np.ascontiguousarray(batched, dtype=np.float32), scale, (pad_w, pad_h)

    def detect(self, frame_bgr: npt.NDArray[np.uint8], conf: float) -> sv.Detections:
        orig_h, orig_w = frame_bgr.shape[:2]
        blob, scale, (pad_w, pad_h) = self._preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        predictions = np.squeeze(outputs[0], axis=0)  # (4 + num_classes, N)
        if predictions.ndim != 2 or predictions.shape[0] < 5:
            return sv.Detections.empty()

        preds = predictions.T  # (N, 4 + num_classes)
        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        mask = confidences >= conf
        if not np.any(mask):
            return sv.Detections.empty()

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        w = boxes_cxcywh[:, 2]
        h = boxes_cxcywh[:, 3]

        x1 = (cx - w / 2.0 - pad_w) / scale
        y1 = (cy - h / 2.0 - pad_h) / scale
        x2 = (cx + w / 2.0 - pad_w) / scale
        y2 = (cy + h / 2.0 - pad_h) / scale

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        xywh_for_nms = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            bboxes=xywh_for_nms,
            scores=confidences.tolist(),
            score_threshold=float(conf),
            nms_threshold=float(self.iou_threshold),
        )
        if len(indices) == 0:
            return sv.Detections.empty()

        keep = np.array(indices, dtype=np.int64).flatten()
        xyxy = np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], axis=1).astype(np.float32)
        return sv.Detections(
            xyxy=xyxy,
            confidence=confidences[keep].astype(np.float32),
            class_id=class_ids[keep].astype(np.int64),
        )


def build_detector(settings: Settings) -> WildlifeDetector:
    """Create the configured wildlife detector with safe fallback."""
    backend = settings.detector_backend
    if backend == "mock":
        logger.info("Using MockDetector (configured)")
        return MockDetector()

    if backend in ("auto", "onnx"):
        if settings.model_path.exists():
            start = time.perf_counter()
            detector = OnnxYoloDetector(
                model_path=settings.model_path,
                iou_threshold=settings.iou_threshold,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.info(
                "ONNX detector ready",
                extra={"extra_fields": {"load_ms": round(elapsed_ms, 2)}},
            )
            return detector
        if backend == "onnx":
            logger.warning(
                "Configured ONNX model not found; falling back to MockDetector",
                extra={"extra_fields": {"model_path": str(settings.model_path)}},
            )
        else:
            logger.info(
                "ONNX model not found at path; falling back to MockDetector",
                extra={"extra_fields": {"model_path": str(settings.model_path)}},
            )
        return MockDetector()

    logger.warning(
        "Unsupported detector backend requested; falling back to MockDetector",
        extra={"extra_fields": {"requested_backend": backend}},
    )
    return MockDetector()
