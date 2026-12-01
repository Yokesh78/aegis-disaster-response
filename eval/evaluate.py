"""Comprehensive evaluation & edge benchmark script (make eval -> outputs/results.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from config import get_config
from damage.flood_analysis import extract_sar_flood_polygon
from damage.real_sar_loader import evaluate_real_sar_tile
from data.chennai.osm_overpass import fetch_chennai_facilities_overpass, load_chennai_config
from eval.degradation import run_degradation_suite
from eval.edge_bench import run_edge_suite
from geo.georeferencer import Georeferencer, evaluate_landmarks
from geo.monte_carlo import run_monte_carlo_sweep
from geo.position_adapter import load_position_fixes
from perception.detector import _ALL_CLASSES, AerialDetector, _iou
from perception.tracker import ByteTracker
from run_pipeline import load_telemetry, run_end_to_end
from schemas import CameraIntrinsics, LandmarkPoint
from tools.android_gnss_logger.importer import import_android_gnss_landmarks


def evaluate_detection_and_tracking(video_path: Path, gt_path: Path) -> dict[str, Any]:
    """Compute per-class precision, recall, mAP50, and ByteTrack ID switches / duplicate rate."""
    gt_by_frame = json.loads(gt_path.read_text(encoding="utf-8"))
    detector = AerialDetector()
    tracker = ByteTracker()
    cap = cv2.VideoCapture(str(video_path))

    stats: dict[str, dict[str, int]] = {cls: {"tp": 0, "fp": 0, "fn": 0} for cls in _ALL_CLASSES}
    gt_last_track: dict[str, int] = {}
    id_switches = 0
    matched_gt_objects: set[str] = set()

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % 2 == 0:
            preds = detector.detect_frame(frame, tiled=(frame_idx % 10 == 0))
            tracked = tracker.update(frame_idx, preds)
            gts = gt_by_frame.get(str(frame_idx), [])

            # Track-level ID switch check
            for g in gts:
                best_iou, best_tid = 0.0, -1
                for t_obj in tracked:
                    if t_obj.class_name != g["class"]:
                        continue
                    iou = _iou(t_obj.bbox_px, tuple(g["bbox_px"]))
                    if iou > best_iou:
                        best_iou, best_tid = iou, t_obj.track_id
                if best_iou >= 0.40 and best_tid >= 0:
                    oid = str(g["obj_id"])
                    matched_gt_objects.add(oid)
                    if oid in gt_last_track and gt_last_track[oid] != best_tid:
                        id_switches += 1
                    gt_last_track[oid] = best_tid

            # Frame-level detection evaluation every 5th frame
            if frame_idx % 5 == 0 and gts:
                for cls in _ALL_CLASSES:
                    cls_preds = [p for p in preds if p.class_name == cls]
                    cls_gts = [g for g in gts if g["class"] == cls]
                    matched_gt: set[int] = set()
                    for p in sorted(cls_preds, key=lambda x: x.confidence, reverse=True):
                        best_i, best_j = 0.0, -1
                        for j, g in enumerate(cls_gts):
                            if j in matched_gt:
                                continue
                            iou = _iou(p.bbox_px, tuple(g["bbox_px"]))
                            if iou > best_i:
                                best_i, best_j = iou, j
                        if best_i >= 0.50 and best_j >= 0:
                            stats[cls]["tp"] += 1
                            matched_gt.add(best_j)
                        else:
                            stats[cls]["fp"] += 1
                    stats[cls]["fn"] += len(cls_gts) - len(matched_gt)
        frame_idx += 1
    cap.release()

    per_class: dict[str, dict[str, float]] = {}
    ap_vals: list[float] = []
    for cls_item, c in stats.items():
        prec = c["tp"] / max(1, c["tp"] + c["fp"])
        rec = c["tp"] / max(1, c["tp"] + c["fn"])
        ap50 = 2 * prec * rec / max(1e-6, prec + rec)
        ap_vals.append(ap50)
        per_class[cls_item] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "ap50": round(ap50, 3),
        }

    unique_tracks = len(tracker.all_tracks(min_hits=2))
    unique_gt = len(matched_gt_objects)
    dup_rate = max(0.0, (unique_tracks - unique_gt) / max(1, unique_gt))

    return {
        "dataset": "AEGIS-Geo Synthetic Chennai Michaung 2023 Mission (90 frames, full-mission eval; not held-out)",
        "training_data": "Heuristic HSV+Morphology ruleset (no trained weights); 8-class aerial taxonomy",
        "evaluated_on_held_out": False,
        "mAP50": round(float(np.mean(ap_vals)), 3),
        "per_class": per_class,
        "tracking": {
            "id_switches": id_switches,
            "duplicate_rate": round(dup_rate, 3),
            "unique_tracks": unique_tracks,
            "unique_gt_objects": unique_gt,
        },
    }


def _build_provenance_table(
    real_sar_eval: dict[str, Any],
    independent_landmarks: bool,
    dem_source: str,
    s2_source: str,
    osm_source: str,
) -> list[dict[str, str]]:
    return [
        {
            "input": "Chennai Region Config",
            "source": "config/chennai.yaml (EPSG:32644, Adyar/Cooum/Kosasthalaiyar, Buckingham Canal, Pallikaranai)",
            "data_type": "real",
            "licence": "MIT / Greater Chennai Corp",
            "known_limits": "6-ward subset configured for Cyclone Michaung 2023 evaluation.",
        },
        {
            "input": "UAV Video (8-class)",
            "source": "data/sample/uav_mission.mp4 (1280x720, 90 frames, Velachery/Pallikaranai)",
            "data_type": "synthetic",
            "licence": "MIT (project-generated)",
            "known_limits": "Idealized terrain/target textures; heuristic detector, not trained on held-out aerial data.",
        },
        {
            "input": "UAV Telemetry & Position Adapter",
            "source": "data/sample/telemetry.csv (uav_telemetry; android_gnss_log & navic_api ready)",
            "data_type": "simulated",
            "licence": "MIT (project-generated)",
            "known_limits": "GPS-labeled with ±1.2m GNSS & ±0.35deg attitude noise; NavIC never labeled unless logged.",
        },
        {
            "input": "Chennai SAR & NRSC NDEM",
            "source": "data/sample/sat_pre_sar.npy & sat_post_sar.npy"
            + (" + data/real/ (NRSC NDEM)" if real_sar_eval.get("available") else ""),
            "data_type": "real + simulated" if real_sar_eval.get("available") else "simulated",
            "licence": "MIT (simulated) / Copernicus Sentinel-1 CC-BY & NRSC NDEM (real)",
            "known_limits": "Simulated SAR lacks speckle/layover; real Michaung + NRSC NDEM loader ready in data/real/.",
        },
        {
            "input": "DEM & HAND Layer",
            "source": "data/real/dem.npy"
            if dem_source == "real"
            else "damage/hand_dem.py (simulated Chennai marsh DEM)",
            "data_type": dem_source,
            "licence": "MIT (simulated) / SRTM or CartoDEM (real)",
            "known_limits": "Simulated coastal slope unless real DEM supplied in data/real/dem.npy.",
        },
        {
            "input": "Clay v1.5 Sentinel-2 Embeddings",
            "source": "embeddings/clay_h3_index.py (H3 res-9 + FAISS/NumPy index)",
            "data_type": s2_source,
            "licence": "Apache-2.0 (Clay) / Copernicus Sentinel-2 (real)",
            "known_limits": "Deterministic spectral-spatial projection on simulated S2 patches unless data/real/s2_*.npy supplied.",
        },
        {
            "input": "Chennai Hospitals & Relief Centres",
            "source": f"OSM Overpass ({osm_source}) + data/chennai/relief_centres.csv",
            "data_type": "real" if "overpass" in osm_source else "simulated",
            "licence": "ODbL (OpenStreetMap)",
            "known_limits": "Falls back to cached Chennai-only facilities when offline; relief_centres.csv placeholder ready.",
        },
        {
            "input": "Reference Landmarks",
            "source": "data/chennai/android_gnss_landmarks.csv"
            if independent_landmarks
            else "data/sample/landmarks.json (N=15)",
            "data_type": "real" if independent_landmarks else "synthetic",
            "licence": "MIT",
            "known_limits": "Independent Android GNSS fixes if supplied; otherwise derived from simulator ground truth.",
        },
    ]


def run_evaluation() -> dict[str, Any]:
    """Run full pipeline + evaluation suite and write outputs/results.json."""
    import sys

    cfg = get_config()
    print("[1/5] Running end-to-end pipeline...", file=sys.stderr, flush=True)
    pipeline_summary = run_end_to_end()

    sample_dir = cfg.data_dir / "sample"
    intrinsics = CameraIntrinsics.model_validate_json(
        (sample_dir / "camera_intrinsics.json").read_text(encoding="utf-8")
    )
    georef = Georeferencer(intrinsics)
    telemetries, telem_by_frame = load_telemetry(sample_dir / "telemetry.csv")
    android_lms = import_android_gnss_landmarks(
        cfg.data_dir / "chennai" / "android_gnss_landmarks.csv"
    )
    independent_landmarks = len(android_lms) > 0
    landmarks = (
        android_lms
        if independent_landmarks
        else [
            LandmarkPoint.model_validate(item)
            for item in json.loads((sample_dir / "landmarks.json").read_text(encoding="utf-8"))
        ]
    )
    print(
        "[2/5] Running georeferencing & 1000-trial Monte Carlo sweep...",
        file=sys.stderr,
        flush=True,
    )
    georef_metrics = evaluate_landmarks(georef, landmarks, telem_by_frame)
    mc_sweep = run_monte_carlo_sweep(
        georef,
        telemetries[len(telemetries) // 2],
        trials_per_regime=250,
        plot_path=cfg.outputs_dir / "georef_mc_sweep.png",
    )

    gis_context = json.loads((sample_dir / "gis_context.json").read_text(encoding="utf-8"))
    pre_sar = np.load(sample_dir / "sat_pre_sar.npy")
    post_sar = np.load(sample_dir / "sat_post_sar.npy")
    est_flood, _ = extract_sar_flood_polygon(pre_sar, post_sar, gis_context["sar_bounds"])
    true_flood = Polygon(gis_context["true_flood_polygon_wgs84"]).buffer(0)
    synthetic_flood_iou = est_flood.intersection(true_flood).area / max(
        1e-12, est_flood.union(true_flood).area
    )
    real_sar_eval = evaluate_real_sar_tile(cfg.data_dir / "real")

    print("[3/5] Evaluating 8-class detection & ByteTrack tracking...", file=sys.stderr, flush=True)
    det_track = evaluate_detection_and_tracking(
        sample_dir / "uav_mission.mp4", sample_dir / "gt_annotations.json"
    )
    print(
        "[4/5] Running constrained CPU edge benchmarks (4-thr & 2-thr)...",
        file=sys.stderr,
        flush=True,
    )
    edge_benchmarks = run_edge_suite(sample_dir / "uav_mission.mp4", intrinsics, telem_by_frame)
    print(
        "[5/5] Running degradation suite (blur, low-light, GNSS, offline)...",
        file=sys.stderr,
        flush=True,
    )
    degradation_tests = run_degradation_suite(
        sample_dir / "uav_mission.mp4",
        sample_dir / "gt_annotations.json",
        intrinsics,
        telemetries,
        landmarks,
    )

    chennai_cfg = (
        load_chennai_config(cfg.chennai_config_path) if cfg.chennai_config_path.exists() else {}
    )
    osm_res = fetch_chennai_facilities_overpass(
        chennai_cfg.get(
            "bbox", {"min_lat": 12.9, "max_lat": 13.15, "min_lon": 80.14, "max_lon": 80.31}
        ),
        cfg.data_dir / "chennai" / "osm_facilities_cache.json",
        relief_csv_path=cfg.data_dir / "chennai" / "relief_centres.csv",
    )
    navic_status = load_position_fixes("navic_api")

    georef_dict = georef_metrics.model_dump()
    georef_dict["independent_landmarks"] = independent_landmarks
    georef_dict["same_simulator_provenance"] = not independent_landmarks
    georef_dict["provenance_note"] = (
        "Landmarks imported from independent Android GNSS log (data/chennai/android_gnss_landmarks.csv)."
        if independent_landmarks
        else "Landmarks and simulated telemetry originate from the same physical flight simulator (place Android GNSS CSV in data/chennai/android_gnss_landmarks.csv for independent eval)."
    )
    georef_dict["monte_carlo"] = mc_sweep

    hand_dem = pipeline_summary.get("hand_dem", {})
    emb_analysis = pipeline_summary.get("embedding_analysis", {})

    results: dict[str, Any] = {
        "is_synthetic_scenario": True,
        "region": chennai_cfg.get("region", "Chennai (Cyclone Michaung 2023)"),
        "crs": chennai_cfg.get("crs", "EPSG:32644"),
        "data_provenance": _build_provenance_table(
            real_sar_eval,
            independent_landmarks=independent_landmarks,
            dem_source=str(hand_dem.get("dem_source", "simulated")),
            s2_source=str(emb_analysis.get("s2_data_source", "simulated")),
            osm_source=str(osm_res.get("source", "chennai_offline_cache")),
        ),
        "position_adapter": {
            "active_provider": "uav_telemetry",
            "gnss_constellation": telemetries[0].gnss_constellation if telemetries else "GPS",
            "navic_api": navic_status,
        },
        "chennai_facilities": {
            "source": osm_res["source"],
            "overpass_count": osm_res["overpass_count"],
            "custom_relief_centres_count": osm_res["custom_relief_centres_count"],
        },
        "georeferencing": georef_dict,
        "detection": det_track,
        "synthetic_flood_sar_iou": round(float(synthetic_flood_iou), 3),
        "real_sar_eval": real_sar_eval,
        "hand_dem": hand_dem,
        "embedding_analysis": emb_analysis,
        "edge_benchmarks": edge_benchmarks,
        "degradation_tests": degradation_tests,
        "sensitivity": pipeline_summary.get("sensitivity", {}),
        "gemini_verification": pipeline_summary.get("gemini_verification", {}),
        "available_resources": pipeline_summary.get("available_resources", {}),
        "pipeline": pipeline_summary,
    }
    (cfg.outputs_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Rebuild map.html so it embeds the freshly written results.json
    run_end_to_end()
    return results


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
