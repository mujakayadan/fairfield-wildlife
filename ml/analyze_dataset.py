"""Dataset audit for Fairfield_Wildlife_Detector-3.

Computes per-split image & class instance counts, bounding box area
distributions, image resolution stats, and exact/perceptual-hash
duplicate & cross-split leakage checks across train, valid, and test.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image

DATASET_ROOT = Path(
    r"D:\Codes\wildlife\Fairfiled_Wildlife_Detector_YOLO\Fairfield_Wildlife_Detector-3"
)
RESULTS_DIR = Path(__file__).resolve().parent / "results"

CLASS_NAMES = ["bobcat", "deer", "opossum", "raccoon", "squirrel"]
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def phash_to_uint64(ph: imagehash.ImageHash) -> int:
    """Convert an 8x8 ImageHash boolean array to a 64-bit integer."""
    bits = ph.hash.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def summarize_array(values: list[float]) -> dict[str, float]:
    """Return summary statistics for a non-empty list of floats."""
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def audit_split(split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit a single split and return summary stats plus per-image records."""
    split_dir = DATASET_ROOT / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    class_instance_counts = {name: 0 for name in CLASS_NAMES}
    class_image_counts = {name: 0 for name in CLASS_NAMES}
    areas_all: list[float] = []
    areas_by_class: dict[str, list[float]] = {name: [] for name in CLASS_NAMES}
    aspect_ratios: list[float] = []
    resolutions: dict[str, int] = defaultdict(int)
    empty_label_images = 0
    missing_label_files = 0
    total_boxes = 0

    records: list[dict[str, Any]] = []

    for img_path in image_paths:
        raw_bytes = img_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        with Image.open(img_path) as im:
            w_px, h_px = im.size
            resolutions[f"{w_px}x{h_px}"] += 1
            ph = imagehash.phash(im.convert("RGB"))
            ph_int = phash_to_uint64(ph)

        label_path = labels_dir / f"{img_path.stem}.txt"
        classes_in_img: set[str] = set()

        if not label_path.exists():
            missing_label_files += 1
            empty_label_images += 1
        else:
            lines = [
                ln.strip()
                for ln in label_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not lines:
                empty_label_images += 1
            for ln in lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if not (0 <= cls_id < len(CLASS_NAMES)):
                    continue
                cls_name = CLASS_NAMES[cls_id]
                bw = float(parts[3])
                bh = float(parts[4])
                area = bw * bh
                class_instance_counts[cls_name] += 1
                classes_in_img.add(cls_name)
                areas_all.append(area)
                areas_by_class[cls_name].append(area)
                if bh > 0:
                    aspect_ratios.append(bw / bh)
                total_boxes += 1

        for cls_name in classes_in_img:
            class_image_counts[cls_name] += 1

        records.append(
            {
                "split": split,
                "filename": img_path.name,
                "sha256": sha256,
                "phash_hex": str(ph),
                "phash_int": ph_int,
            }
        )

    area_buckets = {
        "small_lt_0.01": int(sum(1 for a in areas_all if a < 0.01)),
        "medium_0.01_to_0.10": int(sum(1 for a in areas_all if 0.01 <= a < 0.10)),
        "large_ge_0.10": int(sum(1 for a in areas_all if a >= 0.10)),
    }

    split_summary = {
        "num_images": len(image_paths),
        "num_boxes": total_boxes,
        "empty_label_images": empty_label_images,
        "missing_label_files": missing_label_files,
        "class_instance_counts": class_instance_counts,
        "class_image_counts": class_image_counts,
        "bbox_area_stats": summarize_array(areas_all),
        "bbox_area_by_class": {
            name: summarize_array(vals) for name, vals in areas_by_class.items()
        },
        "bbox_area_buckets": area_buckets,
        "bbox_aspect_ratio_stats": summarize_array(aspect_ratios),
        "top_resolutions": dict(
            sorted(resolutions.items(), key=lambda kv: kv[1], reverse=True)[:10]
        ),
    }
    return split_summary, records


def check_duplicates_and_leakage(
    records_by_split: dict[str, list[dict[str, Any]]],
    near_threshold: int = 4,
) -> dict[str, Any]:
    """Check exact SHA-256 and perceptual-hash duplicates within and across splits."""
    # 1. Exact SHA-256 duplicates
    sha_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split, recs in records_by_split.items():
        for r in recs:
            sha_map[r["sha256"]].append((split, r["filename"]))

    within_split_sha: dict[str, int] = {s: 0 for s in SPLITS}
    cross_split_sha_pairs: dict[str, list[dict[str, Any]]] = {
        "train_valid": [],
        "train_test": [],
        "valid_test": [],
    }

    for sha, occs in sha_map.items():
        if len(occs) <= 1:
            continue
        by_split: dict[str, list[str]] = defaultdict(list)
        for sp, fn in occs:
            by_split[sp].append(fn)
        for sp, fns in by_split.items():
            if len(fns) > 1:
                within_split_sha[sp] += len(fns) - 1
        split_pairs = [
            ("train", "valid", "train_valid"),
            ("train", "test", "train_test"),
            ("valid", "test", "valid_test"),
        ]
        for s1, s2, key in split_pairs:
            if s1 in by_split and s2 in by_split:
                cross_split_sha_pairs[key].append(
                    {
                        "sha256": sha[:16],
                        s1: by_split[s1],
                        s2: by_split[s2],
                    }
                )

    # 2. Exact & near-duplicate pHash across splits (vectorized Hamming distance)
    def compare_phash(s1: str, s2: str) -> dict[str, Any]:
        r1 = records_by_split[s1]
        r2 = records_by_split[s2]
        arr1 = np.array([r["phash_int"] for r in r1], dtype=np.uint64)
        arr2 = np.array([r["phash_int"] for r in r2], dtype=np.uint64)

        exact_matches: list[dict[str, Any]] = []
        near_matches: list[dict[str, Any]] = []
        matched_s2_exact: set[int] = set()
        matched_s2_near: set[int] = set()

        # Compare each element of smaller split (s2) against all of s1
        for j, val2 in enumerate(arr2):
            xor = np.bitwise_xor(arr1, val2)
            # Vectorized popcount via bit_count (NumPy >= 2.0) or unpackbits
            dists = np.bitwise_count(xor)
            min_idx = int(np.argmin(dists))
            min_dist = int(dists[min_idx])
            if min_dist == 0:
                matched_s2_exact.add(j)
                exact_matches.append(
                    {
                        s1: r1[min_idx]["filename"],
                        s2: r2[j]["filename"],
                        "hamming": 0,
                    }
                )
            elif min_dist <= near_threshold:
                matched_s2_near.add(j)
                near_matches.append(
                    {
                        s1: r1[min_idx]["filename"],
                        s2: r2[j]["filename"],
                        "hamming": min_dist,
                    }
                )

        return {
            f"{s2}_images_with_exact_phash_in_{s1}": len(matched_s2_exact),
            f"{s2}_images_with_near_phash_le_{near_threshold}_in_{s1}": len(
                matched_s2_near
            ),
            "exact_examples": exact_matches[:10],
            "near_examples": near_matches[:10],
        }

    # Within-split exact phash counts
    within_split_phash_exact: dict[str, int] = {}
    for sp, recs in records_by_split.items():
        seen: set[int] = set()
        dups = 0
        for r in recs:
            if r["phash_int"] in seen:
                dups += 1
            else:
                seen.add(r["phash_int"])
        within_split_phash_exact[sp] = dups

    return {
        "within_split_exact_sha256_duplicates": within_split_sha,
        "cross_split_exact_sha256_leakage": {
            k: {"count": len(v), "examples": v[:10]}
            for k, v in cross_split_sha_pairs.items()
        },
        "within_split_exact_phash_duplicates": within_split_phash_exact,
        "cross_split_phash_leakage": {
            "train_valid": compare_phash("train", "valid"),
            "train_test": compare_phash("train", "test"),
            "valid_test": compare_phash("valid", "test"),
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits_out: dict[str, Any] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}

    for split in SPLITS:
        print(f"Auditing split: {split}...")
        summary, records = audit_split(split)
        splits_out[split] = summary
        records_by_split[split] = records

    print("Checking exact SHA-256 and pHash duplicates / cross-split leakage...")
    leakage = check_duplicates_and_leakage(records_by_split, near_threshold=4)

    total_images = sum(splits_out[s]["num_images"] for s in SPLITS)
    total_boxes = sum(splits_out[s]["num_boxes"] for s in SPLITS)

    output = {
        "dataset_root": str(DATASET_ROOT),
        "classes": CLASS_NAMES,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "splits": splits_out,
        "duplicates_and_leakage": leakage,
    }

    out_path = RESULTS_DIR / "dataset_audit.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved dataset audit to {out_path}")

    # Concise console summary
    for s in SPLITS:
        sp = splits_out[s]
        print(
            f"  [{s}] images={sp['num_images']}, boxes={sp['num_boxes']}, "
            f"empty={sp['empty_label_images']}, counts={sp['class_instance_counts']}"
        )
    print("  Cross-split SHA-256 leakage:", {
        k: v["count"] for k, v in leakage["cross_split_exact_sha256_leakage"].items()
    })
    for pair, info in leakage["cross_split_phash_leakage"].items():
        print(f"  Cross-split pHash ({pair}):", {
            k: v for k, v in info.items() if not k.endswith("_examples")
        })


if __name__ == "__main__":
    main()
