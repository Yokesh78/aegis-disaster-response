"""Loader and IoU evaluator for real Sentinel-1 / Sen1Floods11 tiles in data/real/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from damage.flood_analysis import extract_sar_flood_polygon


def _load_raster(base: Path, stem: str) -> np.ndarray | None:
    npy = base / f"{stem}.npy"
    if npy.exists():
        loaded: np.ndarray = np.load(npy).astype(np.float32)
        return loaded
    for ext in (".png", ".tif", ".tiff"):
        img_path = base / f"{stem}{ext}"
        if img_path.exists():
            arr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if arr is not None:
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                return arr.astype(np.float32)
    return None


def evaluate_real_sar_tile(real_dir: Path) -> dict[str, Any]:
    """Evaluate real Sentinel-1 Michaung 2023 tile against NRSC NDEM inundation reference in data/real/.

    Never fabricates metrics when real data is absent; returns a clear placeholder.
    """
    pre = _load_raster(real_dir, "s1_pre")
    post = _load_raster(real_dir, "s1_post")
    label = _load_raster(real_dir, "nrsc_ndem_flood")
    if label is None:
        label = _load_raster(real_dir, "flood_label")
    bounds_path = real_dir / "bounds.json"

    if pre is None or post is None or label is None or not bounds_path.exists():
        return {
            "available": False,
            "source": "placeholder",
            "nrsc_ndem_iou": None,
            "real_flood_iou": None,
            "expected_files": [
                "data/real/s1_pre.npy (or .png/.tif)",
                "data/real/s1_post.npy (or .png/.tif)",
                "data/real/nrsc_ndem_flood.npy (or flood_label.npy/.png/.tif)",
                "data/real/bounds.json",
            ],
            "note": "No real Chennai Michaung Sentinel-1 + NRSC NDEM tile found in data/real/. See data/real/README.md.",
        }

    bounds = json.loads(bounds_path.read_text(encoding="utf-8"))
    _, pred_mask = extract_sar_flood_polygon(pre, post, bounds)
    pred_bin = pred_mask > 0
    gt_bin = label > 0
    inter = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    iou = round(inter / max(1, union), 4)
    return {
        "available": True,
        "source": "real",
        "nrsc_ndem_iou": iou,
        "real_flood_iou": iou,
        "tile_shape": list(post.shape[:2]),
        "note": "Evaluated against user-supplied NRSC NDEM inundation reference in data/real/.",
    }
