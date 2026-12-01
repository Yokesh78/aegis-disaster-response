"""Single-command end-to-end runner for AEGIS-Geo (make demo)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agents.orchestrator import MissionOrchestrator
from config import get_config
from data.sample_mission import generate_sample_mission
from geo.georeferencer import Georeferencer, evaluate_landmarks
from geo.position_adapter import telemetry_with_constellation
from perception.pipeline import run_onboard_perception
from schemas import CameraIntrinsics, LandmarkPoint, UAVTelemetry
from viz.map_builder import build_map_html
from viz.video_annotator import render_annotated_video


def load_telemetry(csv_path: Path) -> tuple[list[UAVTelemetry], dict[int, UAVTelemetry]]:
    telemetries: list[UAVTelemetry] = []
    by_frame: dict[int, UAVTelemetry] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t = telemetry_with_constellation(row)
            telemetries.append(t)
            by_frame[t.frame] = t
    return telemetries, by_frame


def run_end_to_end() -> dict[str, Any]:
    """Generate/load sample mission and produce all 6 deliverables in outputs/."""
    cfg = get_config()
    sample_dir = cfg.data_dir / "sample"
    if not (sample_dir / "uav_mission.mp4").exists():
        generate_sample_mission(cfg.data_dir)

    intrinsics = CameraIntrinsics.model_validate_json(
        (sample_dir / "camera_intrinsics.json").read_text(encoding="utf-8")
    )
    georef = Georeferencer(intrinsics)
    telemetries, telem_by_frame = load_telemetry(sample_dir / "telemetry.csv")
    landmarks = [
        LandmarkPoint.model_validate(item)
        for item in json.loads((sample_dir / "landmarks.json").read_text(encoding="utf-8"))
    ]
    gis_context = json.loads((sample_dir / "gis_context.json").read_text(encoding="utf-8"))

    # 1. Onboard offline perception + georeferencing (Deliverable 3)
    onboard = run_onboard_perception(
        video_path=sample_dir / "uav_mission.mp4",
        telemetry_by_frame=telem_by_frame,
        georef=georef,
        output_dir=cfg.outputs_dir,
        frame_stride=cfg.frame_stride,
        keyframe_stride=cfg.keyframe_stride,
    )

    # 2. Annotated video (Deliverable 2)
    render_annotated_video(
        video_path=sample_dir / "uav_mission.mp4",
        output_video_path=cfg.outputs_dir / "annotated.mp4",
        frame_tracked=onboard["frame_tracked"],
        telemetry_by_frame=telem_by_frame,
        georef=georef,
    )

    # 3. Post-mission multi-agent pipeline (Deliverable 5)
    orchestrator = MissionOrchestrator(cfg)
    post = orchestrator.run_post_mission(
        records=onboard["records"],
        pre_sar_path=sample_dir / "sat_pre_sar.npy",
        post_sar_path=sample_dir / "sat_post_sar.npy",
        sat_pre_img=sample_dir / "sat_pre.png",
        sat_post_img=sample_dir / "sat_post.png",
        gis_context=gis_context,
        output_dir=cfg.outputs_dir,
        video_path=sample_dir / "uav_mission.mp4",
        frame_width=intrinsics.width,
        frame_height=intrinsics.height,
    )

    # 4. Interactive accessible map (Deliverable 4)
    build_map_html(
        output_path=cfg.outputs_dir / "map.html",
        records=onboard["records"],
        flood_poly=post["flood_polygon"],
        gis_context=gis_context,
        impact=post["impact"],
        telemetries=telemetries,
        plan=post["plan"],
        trace_events=orchestrator.trace_events,
    )

    # 5. Georeferencing accuracy evaluation (Deliverable 6)
    georef_metrics = evaluate_landmarks(georef, landmarks, telem_by_frame)
    (cfg.outputs_dir / "georef_report.json").write_text(
        georef_metrics.model_dump_json(indent=2), encoding="utf-8"
    )

    plan = post["plan"]
    return {
        "detections_count": len(onboard["records"]),
        "onboard_fps": onboard["onboard_fps"],
        "georef_mean_error_m": georef_metrics.mean_error_m,
        "top_zone": plan.recommendations[0].zone_name if plan.recommendations else None,
        "sensitivity": post["sensitivity"],
        "hand_dem": post["hand_dem"],
        "embedding_analysis": post["embedding_analysis"],
        "gemini_verification": post["gemini_verification"],
        "field_summary": post["field_summary"],
        "available_resources": {
            "rescue_boats": cfg.resources.rescue_boats,
            "airlift_sorties": cfg.resources.airlift_sorties,
            "medical_units": cfg.resources.medical_units,
            "road_crews": cfg.resources.road_crews,
        },
        "gemini_stats": post["gemini_stats"],
    }


if __name__ == "__main__":
    summary = run_end_to_end()
    print(json.dumps(summary, indent=2))
