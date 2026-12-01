"""Onboard offline perception pipeline: video -> detection -> tracking -> georeferencing."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2

from geo.georeferencer import Georeferencer
from perception.detector import AerialDetector
from perception.tracker import ByteTracker, TrackedObject
from schemas import DetectionRecord, DetectionsGeoJSON, GeoJSONFeature, UAVTelemetry


def run_onboard_perception(
    video_path: Path,
    telemetry_by_frame: dict[int, UAVTelemetry],
    georef: Georeferencer,
    output_dir: Path,
    frame_stride: int = 2,
    keyframe_stride: int = 10,
) -> dict[str, Any]:
    """Run offline onboard detection, tracking, and georeferencing.

    Produces detections.geojson and detections.csv with one aggregated record per track.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = AerialDetector()
    tracker = ByteTracker()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open UAV video: {video_path}")

    frame_tracked: dict[int, list[TrackedObject]] = {}
    frames_processed = 0
    t0 = time.perf_counter()

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_stride == 0:
            is_keyframe = (frame_idx % keyframe_stride == 0)
            raw_dets = detector.detect_frame(frame, tiled=is_keyframe)
            tracked = tracker.update(frame_idx, raw_dets)
            frame_tracked[frame_idx] = tracked
            frames_processed += 1
        frame_idx += 1
    cap.release()
    elapsed_s = max(1e-6, time.perf_counter() - t0)

    # Aggregate each track into a single georeferenced DetectionRecord
    records: list[DetectionRecord] = []
    for t in tracker.all_tracks(min_hits=2):
        telem = telemetry_by_frame.get(t.best_frame)
        if telem is None:
            continue
        x1, y1, x2, y2 = t.best_bbox_px
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        try:
            lat, lon = georef.pixel_to_wgs84(cx, cy, telem, use_attitude=True)
        except ValueError:
            continue

        rec = DetectionRecord(
            id=f"DET_{t.track_id:04d}",
            track_id=t.track_id,
            **{"class": t.class_name},
            confidence=round(t.best_confidence, 3),
            bbox_px=[x1, y1, x2, y2],
            lat=lat,
            lon=lon,
            frame=t.best_frame,
            timestamp_utc=telem.timestamp_utc,
            source="uav",
            verified_by_gemini=None,
        )
        records.append(rec)

    # Write Deliverable 3: detections.geojson & detections.csv
    features = [
        GeoJSONFeature(
            geometry={"type": "Point", "coordinates": [r.lon, r.lat]},
            properties=r.model_dump(by_alias=True),
        )
        for r in records
    ]
    geojson_obj = DetectionsGeoJSON(features=features)
    geojson_path = output_dir / "detections.geojson"
    geojson_path.write_text(geojson_obj.model_dump_json(indent=2), encoding="utf-8")

    csv_path = output_dir / "detections.csv"
    fieldnames = [
        "id",
        "track_id",
        "class",
        "confidence",
        "bbox_px",
        "lat",
        "lon",
        "frame",
        "timestamp_utc",
        "source",
        "verified_by_gemini",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            row = r.model_dump(by_alias=True)
            row["bbox_px"] = json.dumps(row["bbox_px"])
            w.writerow(row)

    return {
        "records": records,
        "frame_tracked": frame_tracked,
        "frames_processed": frames_processed,
        "total_frames": frame_idx,
        "onboard_fps": round(frames_processed / elapsed_s, 2),
        "geojson_path": str(geojson_path),
        "csv_path": str(csv_path),
    }
