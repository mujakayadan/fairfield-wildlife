"""Held-out test set evaluation and CPU latency benchmark.

Evaluates D:\\Codes\\wildlife\\FWSA\\models\\model.pt and best.onnx on the
243-image held-out test set of Fairfield_Wildlife_Detector-3, extracts
per-class Precision, Recall, F1, mAP@50, mAP@50:95, and confusion matrix,
benchmarks batch=1 CPU inference latency (PyTorch vs ONNX), and writes
structured results to ml/results/eval_summary.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml
from ultralytics import YOLO

DATASET_ROOT = Path(
    r"D:\Codes\wildlife\Fairfiled_Wildlife_Detector_YOLO\Fairfield_Wildlife_Detector-3"
)
PT_MODEL_PATH = Path(r"D:\Codes\wildlife\FWSA\models\model.pt")
ONNX_MODEL_PATH = Path(r"D:\Codes\wildlife\FWSA\models\best.onnx")

ML_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ML_DIR / "results"
LOCAL_DATA_YAML = RESULTS_DIR / "data_local.yaml"

CLASS_NAMES = ["bobcat", "deer", "opossum", "raccoon", "squirrel"]


def write_local_data_yaml() -> Path:
    """Write a local data.yaml pointing to the actual dataset location on disk."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data_cfg = {
        "path": str(DATASET_ROOT),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    LOCAL_DATA_YAML.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return LOCAL_DATA_YAML


def compute_f1(p: float, r: float) -> float:
    """Compute harmonic mean F1 from precision and recall."""
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def extract_val_metrics(metrics: Any) -> dict[str, Any]:
    """Extract overall, per-class, and confusion matrix metrics from Ultralytics Val."""
    box = metrics.box
    per_class: dict[str, dict[str, float]] = {}

    for idx, cls_name in enumerate(CLASS_NAMES):
        p, r, ap50, ap = box.class_result(idx)
        p_f, r_f, ap50_f, ap_f = float(p), float(r), float(ap50), float(ap)
        per_class[cls_name] = {
            "precision": p_f,
            "recall": r_f,
            "f1": compute_f1(p_f, r_f),
            "map50": ap50_f,
            "map50_95": ap_f,
        }

    mp = float(box.mp)
    mr = float(box.mr)
    overall = {
        "precision": mp,
        "recall": mr,
        "f1": compute_f1(mp, mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }

    # Ultralytics ConfusionMatrix: rows = predicted, cols = true (last index = background)
    cm_raw = metrics.confusion_matrix.matrix.tolist()
    cm_labels = [*CLASS_NAMES, "background"]

    return {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": cm_labels,
            "rows_meaning": "predicted",
            "cols_meaning": "ground_truth",
            "matrix": cm_raw,
        },
        "speed_ms_per_image": {
            k: float(v) for k, v in metrics.speed.items()
        },
    }


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Compute latency summary statistics and FPS from per-image timings in ms."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "samples": int(arr.size),
        "mean_ms": mean_ms,
        "std_ms": float(np.std(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "fps": float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
    }


def benchmark_ultralytics_e2e(
    model_path: Path,
    image_paths: list[Path],
    task: str | None = None,
    warmup: int = 10,
    num_runs: int = 100,
) -> dict[str, float]:
    """Benchmark end-to-end Ultralytics predict(batch=1) on CPU."""
    model = YOLO(str(model_path), task=task) if task else YOLO(str(model_path))
    warmup_imgs = image_paths[:warmup]
    bench_imgs = [image_paths[i % len(image_paths)] for i in range(num_runs)]

    for img in warmup_imgs:
        model.predict(
            source=str(img),
            imgsz=640,
            device="cpu",
            verbose=False,
            save=False,
        )

    latencies_ms: list[float] = []
    for img in bench_imgs:
        t0 = time.perf_counter()
        model.predict(
            source=str(img),
            imgsz=640,
            device="cpu",
            verbose=False,
            save=False,
        )
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return summarize_latencies(latencies_ms)


def _bench_torch_forward(
    pt_model: Any, shape: tuple[int, int, int, int], warmup: int, num_runs: int
) -> dict[str, float]:
    """Benchmark a PyTorch model forward pass for a fixed NCHW input shape."""
    dummy_np = np.random.default_rng(42).random(shape, dtype=np.float32)
    dummy_torch = torch.from_numpy(dummy_np)
    with torch.no_grad():
        for _ in range(warmup):
            _ = pt_model(dummy_torch)
        latencies: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = pt_model(dummy_torch)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
    stats = summarize_latencies(latencies)
    stats["input_shape"] = list(shape)
    return stats


def benchmark_raw_forward(warmup: int = 20, num_runs: int = 100) -> dict[str, Any]:
    """Benchmark pure model forward pass (PyTorch CPU vs ONNX Runtime CPU, batch=1)."""
    # ONNX Runtime raw forward (inspect actual fixed input shape, e.g. [1, 3, 800, 800])
    sess_opts = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    onnx_input = sess.get_inputs()[0]
    input_name = onnx_input.name
    raw_shape = onnx_input.shape
    onnx_h = int(raw_shape[2]) if isinstance(raw_shape[2], int) else 640
    onnx_w = int(raw_shape[3]) if isinstance(raw_shape[3], int) else 640
    onnx_shape = (1, 3, onnx_h, onnx_w)

    dummy_onnx = np.random.default_rng(42).random(onnx_shape, dtype=np.float32)
    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy_onnx})
    onnx_latencies: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: dummy_onnx})
        t1 = time.perf_counter()
        onnx_latencies.append((t1 - t0) * 1000.0)
    onnx_stats = summarize_latencies(onnx_latencies)
    onnx_stats["input_shape"] = list(onnx_shape)

    # PyTorch raw forward at both 640x640 and ONNX's native resolution for apples-to-apples
    pt_yolo = YOLO(str(PT_MODEL_PATH))
    pt_model = pt_yolo.model.eval().to("cpu")
    pt_640 = _bench_torch_forward(pt_model, (1, 3, 640, 640), warmup, num_runs)
    pt_matched = (
        _bench_torch_forward(pt_model, onnx_shape, warmup, num_runs)
        if onnx_shape != (1, 3, 640, 640)
        else pt_640
    )

    return {
        "pytorch_cpu": pt_matched,
        "pytorch_cpu_640": pt_640,
        "onnxruntime_cpu": onnx_stats,
    }


def main() -> None:
    data_yaml = write_local_data_yaml()
    test_images = sorted((DATASET_ROOT / "test" / "images").iterdir())
    test_images = [
        p for p in test_images if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    print(f"Found {len(test_images)} held-out test images.")

    print("Evaluating PyTorch model (model.pt) on held-out test split...")
    pt_model = YOLO(str(PT_MODEL_PATH))
    pt_val = pt_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        batch=16,
        device="cpu",
        plots=True,
        project=str(RESULTS_DIR / "ultralytics_runs"),
        name="pt_test",
        exist_ok=True,
        verbose=False,
    )
    pt_metrics = extract_val_metrics(pt_val)

    print("Evaluating ONNX model (best.onnx) on held-out test split...")
    onnx_model = YOLO(str(ONNX_MODEL_PATH), task="detect")
    onnx_val = onnx_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        batch=1,
        device="cpu",
        plots=True,
        project=str(RESULTS_DIR / "ultralytics_runs"),
        name="onnx_test",
        exist_ok=True,
        verbose=False,
    )
    onnx_metrics = extract_val_metrics(onnx_val)

    print("Benchmarking end-to-end Ultralytics CPU latency (batch=1)...")
    e2e_pt = benchmark_ultralytics_e2e(PT_MODEL_PATH, test_images, warmup=10, num_runs=100)
    e2e_onnx = benchmark_ultralytics_e2e(
        ONNX_MODEL_PATH, test_images, task="detect", warmup=10, num_runs=100
    )

    print("Benchmarking raw forward pass CPU latency (batch=1)...")
    raw_bench = benchmark_raw_forward(warmup=20, num_runs=100)

    audit_path = RESULTS_DIR / "dataset_audit.json"
    dataset_audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists()
        else None
    )

    summary = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": int(torch.get_num_threads()),
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
        },
        "models": {
            "pytorch_path": str(PT_MODEL_PATH),
            "pytorch_size_mb": round(PT_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
            "onnx_path": str(ONNX_MODEL_PATH),
            "onnx_size_mb": round(ONNX_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        },
        "test_set": {
            "num_images": len(test_images),
            "classes": CLASS_NAMES,
            "pytorch": pt_metrics,
            "onnx": onnx_metrics,
        },
        "latency_benchmark_batch1_cpu": {
            "end_to_end_ultralytics": {
                "pytorch_cpu": e2e_pt,
                "onnxruntime_cpu": e2e_onnx,
                "speedup_onnx_vs_pt": (
                    e2e_pt["mean_ms"] / e2e_onnx["mean_ms"]
                    if e2e_onnx["mean_ms"] > 0
                    else 0.0
                ),
            },
            "raw_forward": {
                **raw_bench,
                "speedup_onnx_vs_pt": (
                    raw_bench["pytorch_cpu"]["mean_ms"]
                    / raw_bench["onnxruntime_cpu"]["mean_ms"]
                    if raw_bench["onnxruntime_cpu"]["mean_ms"] > 0
                    else 0.0
                ),
            },
        },
        "dataset_audit_summary": (
            {
                "total_images": dataset_audit["total_images"],
                "total_boxes": dataset_audit["total_boxes"],
                "splits": dataset_audit["splits"],
                "duplicates_and_leakage": dataset_audit["duplicates_and_leakage"],
            }
            if dataset_audit
            else None
        ),
    }

    out_path = RESULTS_DIR / "eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary to {out_path}")
    print("PyTorch test overall:", pt_metrics["overall"])
    print("ONNX test overall:", onnx_metrics["overall"])
    print(
        f"E2E CPU batch=1: PyTorch={e2e_pt['mean_ms']:.2f} ms ({e2e_pt['fps']:.2f} FPS), "
        f"ONNX={e2e_onnx['mean_ms']:.2f} ms ({e2e_onnx['fps']:.2f} FPS)"
    )
    print(
        f"Raw Forward CPU batch=1: PyTorch={raw_bench['pytorch_cpu']['mean_ms']:.2f} ms ({raw_bench['pytorch_cpu']['fps']:.2f} FPS), "
        f"ONNX={raw_bench['onnxruntime_cpu']['mean_ms']:.2f} ms ({raw_bench['onnxruntime_cpu']['fps']:.2f} FPS)"
    )


if __name__ == "__main__":
    main()
