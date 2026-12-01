"""DEM and Height Above Nearest Drainage (HAND) flood susceptibility prior."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def compute_hand_raster(
    dem_m: np.ndarray,
    drainage_mask: np.ndarray,
) -> np.ndarray:
    """Compute Height Above Nearest Drainage (HAND) in meters.

    For each cell, subtracts the elevation of its nearest drainage cell
    (using Euclidean distance transform nearest-neighbor indices).
    """
    drain_inv = np.where(drainage_mask > 0, 0, 1).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        drain_inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    drain_coords = np.argwhere(drainage_mask > 0)
    if len(drain_coords) == 0:
        return np.maximum(0.0, dem_m - float(np.min(dem_m))).astype(np.float32)

    # Map each 1-based label from distanceTransformWithLabels to nearest drainage elevation
    drain_elevs = dem_m[drainage_mask > 0]
    # Vectorized nearest-drainage elevation lookup via label-1 index clamped
    idx = np.clip(labels - 1, 0, len(drain_elevs) - 1)
    hand_arr: np.ndarray = np.maximum(0.0, dem_m - drain_elevs[idx]).astype(np.float32)
    return hand_arr


def evaluate_zone_hand(
    zones: list[dict[str, Any]],
    bounds: dict[str, float],
    real_dem_path: Path | None = None,
) -> dict[str, Any]:
    """Load real DEM if supplied or build simulated Chennai coastal/marsh DEM, then compute zone HAND."""
    if real_dem_path is not None and real_dem_path.exists():
        dem_m = np.load(real_dem_path).astype(np.float32)
        dem_source = "real"
    else:
        size = 128
        yy, xx = np.mgrid[0:size, 0:size]
        # Simulated Chennai Velachery/Pallikaranai topography: low marsh in NW/center, higher ridge in SE
        dem_m = (1.2 + 0.045 * xx + 0.035 * yy + 0.3 * np.sin(xx * 0.15)).astype(np.float32)
        dem_source = "simulated"

    h, w = dem_m.shape
    drainage_mask = np.zeros((h, w), dtype=np.uint8)
    # Adyar / Pallikaranai / Buckingham drainage channel running through low-lying corridor
    for r in range(h):
        c = int(np.clip(28 + 18 * np.sin(r / 20.0), 0, w - 1))
        drainage_mask[r, max(0, c - 1) : min(w, c + 2)] = 1

    hand_m = compute_hand_raster(dem_m, drainage_mask)
    min_lat, max_lat = bounds["min_lat"], bounds["max_lat"]
    min_lon, max_lon = bounds["min_lon"], bounds["max_lon"]

    per_zone: dict[str, dict[str, float]] = {}
    for z in zones:
        row = int(np.clip((max_lat - z["lat"]) / max(1e-9, max_lat - min_lat) * (h - 1), 0, h - 1))
        col = int(np.clip((z["lon"] - min_lon) / max(1e-9, max_lon - min_lon) * (w - 1), 0, w - 1))
        r0, r1 = max(0, row - 6), min(h, row + 7)
        c0, c1 = max(0, col - 6), min(w, col + 7)
        mean_hand = float(np.mean(hand_m[r0:r1, c0:c1]))
        susceptibility = float(np.clip(1.0 - mean_hand / 6.0, 0.0, 1.0))
        per_zone[z["zone_id"]] = {
            "mean_hand_m": round(mean_hand, 2),
            "hand_susceptibility": round(susceptibility, 3),
        }

    return {
        "dem_source": dem_source,
        "mean_scene_hand_m": round(float(np.mean(hand_m)), 2),
        "per_zone": per_zone,
    }
