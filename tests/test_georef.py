"""Unit tests for georeferencing geometry, synthetic nadir, and attitude ablation."""

from __future__ import annotations

from pathlib import Path

from damage.real_sar_loader import evaluate_real_sar_tile
from geo.georeferencer import Georeferencer, evaluate_landmarks, haversine_m
from geo.monte_carlo import run_monte_carlo_sweep
from geo.position_adapter import load_position_fixes, normalize_constellation
from schemas import CameraIntrinsics, LandmarkPoint, UAVTelemetry
from tools.android_gnss_logger.importer import import_android_gnss_landmarks


def _default_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=1000.0,
        fy=1000.0,
        cx=640.0,
        cy=360.0,
        width=1280,
        height=720,
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )


def test_synthetic_nadir_center_pixel() -> None:
    """Principal point at pure nadir must project directly to UAV lat/lon."""
    georef = Georeferencer(_default_intrinsics())
    telem = UAVTelemetry(
        frame=0,
        timestamp_utc="2026-11-28T07:30:00Z",
        lat=12.6915,
        lon=79.9760,
        rel_alt_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        gimbal_pitch_deg=-90.0,
    )
    lat, lon = georef.pixel_to_wgs84(640.0, 360.0, telem)
    assert haversine_m(lat, lon, telem.lat, telem.lon) < 0.05


def test_synthetic_nadir_known_ground_offset() -> None:
    """At 100m altitude and fx=1000, +100px right (u=740) and +100px up (v=260) = 10m E, 10m N."""
    georef = Georeferencer(_default_intrinsics())
    telem = UAVTelemetry(
        frame=0,
        timestamp_utc="2026-11-28T07:30:00Z",
        lat=12.6915,
        lon=79.9760,
        rel_alt_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        gimbal_pitch_deg=-90.0,
    )
    east_m, north_m = georef.pixel_to_enu(740.0, 260.0, telem)
    assert abs(east_m - 10.0) < 1e-6
    assert abs(north_m - 10.0) < 1e-6


def test_attitude_ablation_differs_when_tilted() -> None:
    """Pitch/roll correction changes ground projection significantly under tilt."""
    georef = Georeferencer(_default_intrinsics())
    telem = UAVTelemetry(
        frame=1,
        timestamp_utc="2026-11-28T07:30:01Z",
        lat=12.6915,
        lon=79.9760,
        rel_alt_m=100.0,
        yaw_deg=0.0,
        pitch_deg=6.0,
        roll_deg=-4.0,
        gimbal_pitch_deg=-85.0,
    )
    e_with, n_with = georef.pixel_to_enu(640.0, 360.0, telem, use_attitude=True)
    e_no, n_no = georef.pixel_to_enu(640.0, 360.0, telem, use_attitude=False)
    assert abs(e_with - e_no) > 5.0 or abs(n_with - n_no) > 5.0


def test_evaluate_landmarks_passes_target() -> None:
    """Landmark evaluation computes mean, median, RMSE, p90, and passes 10m target."""
    georef = Georeferencer(_default_intrinsics())
    telem = UAVTelemetry(
        frame=0,
        timestamp_utc="2026-11-28T07:30:00Z",
        lat=12.6915,
        lon=79.9760,
        rel_alt_m=100.0,
        yaw_deg=0.0,
        gimbal_pitch_deg=-90.0,
    )
    lat, lon = georef.pixel_to_wgs84(740.0, 260.0, telem)
    lms = [
        LandmarkPoint(
            landmark_id="L1",
            name="Corner",
            frame=0,
            u_px=740.0,
            v_px=260.0,
            true_lat=lat,
            true_lon=lon,
        )
    ]
    metrics = evaluate_landmarks(georef, lms, {0: telem})
    assert metrics.sample_size == 1
    assert metrics.mean_error_m < 0.05
    assert metrics.passes_10m_target is True


def test_monte_carlo_sweep_and_real_sar_placeholder(tmp_path: Path) -> None:
    georef = Georeferencer(_default_intrinsics())
    telem = UAVTelemetry(
        frame=0,
        timestamp_utc="2026-11-28T07:30:00Z",
        lat=12.6915,
        lon=79.9760,
        rel_alt_m=100.0,
        yaw_deg=0.0,
        gimbal_pitch_deg=-90.0,
    )
    mc = run_monte_carlo_sweep(georef, telem, trials_per_regime=50, plot_path=tmp_path / "mc.png")
    assert len(mc["regimes"]) == 4
    assert (tmp_path / "mc.png").exists()

    real_res = evaluate_real_sar_tile(tmp_path / "empty_real")
    assert real_res["available"] is False
    assert real_res["source"] == "placeholder"


def test_position_adapter_and_android_gnss_importer(tmp_path: Path) -> None:
    assert normalize_constellation("GPS") == "GPS"
    assert normalize_constellation("NavIC+GPS") == "NavIC+GPS"
    navic = load_position_fixes("navic_api")
    assert navic["available"] is False

    csv_file = tmp_path / "android.csv"
    csv_file.write_text(
        "timestamp_utc,landmark_id,name,frame,u_px,v_px,lat,lon,alt_m,hdop,fix_accuracy_m,constellation,source\n"
        "2023-12-04T07:30:00Z,ALM1,Velachery Pier,5,640,360,12.975,80.221,12.0,1.1,2.1,GPS+GLONASS,android_gnss_log\n",
        encoding="utf-8",
    )
    lms = import_android_gnss_landmarks(csv_file)
    assert len(lms) == 1
    assert lms[0].gnss_constellation == "GPS+GLONASS"
    assert lms[0].source == "android_gnss_log"

    fixes = load_position_fixes("uav_telemetry", csv_file)
    assert fixes["available"] is True
    assert fixes["count"] == 1

    from data.chennai.osm_overpass import fetch_chennai_facilities_overpass

    cache_f = tmp_path / "osm_cache.json"
    cache_f.write_text(
        '{"source": "osm_overpass_cache", "facilities": [{"id": "OSM_1", "name": "Adyar Hosp", "type": "hospital", "lat": 12.97, "lon": 80.22}]}',
        encoding="utf-8",
    )
    rel_csv = tmp_path / "relief.csv"
    rel_csv.write_text(
        "id,name,type,ward,lat,lon,capacity,source\nRC1,Velachery School,shelter,W177,12.975,80.221,300,gcc\n",
        encoding="utf-8",
    )
    osm_out = fetch_chennai_facilities_overpass(
        {"min_lat": 12.9, "max_lat": 13.15, "min_lon": 80.14, "max_lon": 80.31},
        cache_f,
        relief_csv_path=rel_csv,
    )
    assert osm_out["overpass_count"] == 1
    assert osm_out["custom_relief_centres_count"] == 1


def test_real_sar_tile_iou_and_edge_bench(tmp_path: Path) -> None:
    import json

    import numpy as np

    from config import get_config
    from eval.degradation import run_degradation_suite
    from eval.edge_bench import run_single_benchmark

    pre = np.full((32, 32), -9.0, dtype=np.float32)
    post = pre.copy()
    post[8:24, 8:24] = -20.0
    label = np.zeros((32, 32), dtype=np.float32)
    label[8:24, 8:24] = 1.0
    np.save(tmp_path / "s1_pre.npy", pre)
    np.save(tmp_path / "s1_post.npy", post)
    np.save(tmp_path / "nrsc_ndem_flood.npy", label)
    (tmp_path / "bounds.json").write_text(
        json.dumps({"min_lat": 12.9, "max_lat": 13.0, "min_lon": 80.2, "max_lon": 80.3}),
        encoding="utf-8",
    )
    res = evaluate_real_sar_tile(tmp_path)
    assert res["available"] is True
    assert res["nrsc_ndem_iou"] > 0.85

    cfg = get_config()
    sample = cfg.data_dir / "sample"
    bench = run_single_benchmark(
        sample / "uav_mission.mp4", threads=2, include_tracking_and_georef=False, max_frames=5
    )
    assert bench["fps"] > 0

    from run_pipeline import load_telemetry

    intr = CameraIntrinsics.model_validate_json((sample / "camera_intrinsics.json").read_text())
    telems, _ = load_telemetry(sample / "telemetry.csv")
    lms = [
        LandmarkPoint.model_validate(x) for x in json.loads((sample / "landmarks.json").read_text())
    ]
    deg = run_degradation_suite(
        sample / "uav_mission.mp4", sample / "gt_annotations.json", intr, telems, lms
    )
    assert len(deg) == 5
