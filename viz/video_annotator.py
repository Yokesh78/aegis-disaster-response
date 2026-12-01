"""Generates Deliverable 2: annotated.mp4 with bounding boxes, track ID, lat/lon, and timestamp."""

from __future__ import annotations

from pathlib import Path

import cv2

from geo.georeferencer import Georeferencer
from perception.tracker import TrackedObject
from schemas import UAVTelemetry

# Color-blind-safe Okabe-Ito BGR colors
_CLASS_BGR = {
    "person": (0, 94, 213),         # Vermilion
    "two_wheeler": (220, 180, 30),  # Cyan
    "auto_rickshaw": (0, 215, 255), # Yellow
    "car": (0, 159, 230),           # Amber
    "bus": (200, 60, 180),          # Purple
    "truck": (60, 185, 60),         # Green
    "boat": (245, 245, 245),        # White
    "building": (178, 114, 0),      # Sky Blue
}


def render_annotated_video(
    video_path: Path,
    output_video_path: Path,
    frame_tracked: dict[int, list[TrackedObject]],
    telemetry_by_frame: dict[int, UAVTelemetry],
    georef: Georeferencer,
) -> Path:
    """Render annotated.mp4 with boxes, class, track ID, confidence, lat/lon, and timestamp."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (w, h))

    last_tracked: list[TrackedObject] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in frame_tracked:
            last_tracked = frame_tracked[frame_idx]

        telem = telemetry_by_frame.get(frame_idx)
        # Top telemetry HUD bar
        cv2.rectangle(frame, (0, 0), (w, 34), (15, 23, 42), -1)
        ts_str = telem.timestamp_utc if telem else "N/A"
        uav_str = (
            f"UAV {telem.lat:.5f}, {telem.lon:.5f} | Alt {telem.rel_alt_m:.1f}m"
            if telem
            else "No telemetry"
        )
        cv2.putText(
            frame,
            f"AEGIS-Geo | Frame {frame_idx:03d} | {ts_str} | {uav_str}",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

        for obj in last_tracked:
            x1, y1, x2, y2 = [int(v) for v in obj.bbox_px]
            color = _CLASS_BGR.get(obj.class_name, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            geo_txt = ""
            if telem is not None:
                try:
                    lat, lon = georef.pixel_to_wgs84(
                        0.5 * (x1 + x2), 0.5 * (y1 + y2), telem, use_attitude=True
                    )
                    geo_txt = f" ({lat:.4f},{lon:.4f})"
                except ValueError:
                    geo_txt = ""

            label = f"{obj.class_name} #{obj.track_id} {obj.confidence:.2f}{geo_txt}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(48, y1 - 4)
            cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 3, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return output_video_path
