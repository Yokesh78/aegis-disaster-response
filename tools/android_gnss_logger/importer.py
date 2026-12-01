"""CSV importer for Android GNSS Logger ground-truth landmark fixes."""

from __future__ import annotations

import csv
from pathlib import Path

from geo.position_adapter import normalize_constellation
from schemas import LandmarkPoint


def import_android_gnss_landmarks(csv_path: Path) -> list[LandmarkPoint]:
    """Import independent ground-truth landmark fixes from an Android GNSS CSV log."""
    if not csv_path.exists():
        return []

    landmarks: list[LandmarkPoint] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("landmark_id") or row["landmark_id"].startswith("#"):
                continue
            raw_const = row.get("constellation", "GPS")
            constellation = normalize_constellation(raw_const)
            landmarks.append(
                LandmarkPoint(
                    landmark_id=row["landmark_id"].strip(),
                    name=row.get("name", row["landmark_id"]).strip(),
                    frame=int(row["frame"]),
                    u_px=float(row["u_px"]),
                    v_px=float(row["v_px"]),
                    true_lat=float(row["lat"]),
                    true_lon=float(row["lon"]),
                    gnss_constellation=constellation,
                    hdop=float(row["hdop"]) if row.get("hdop") else None,
                    fix_accuracy_m=float(row["fix_accuracy_m"])
                    if row.get("fix_accuracy_m")
                    else None,
                    source="android_gnss_log",
                )
            )
    return landmarks
