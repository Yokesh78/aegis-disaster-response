"""Deterministic synthetic disaster mission generator for UAV + Satellite + GIS."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pyproj import CRS, Transformer

from geo.georeferencer import Georeferencer
from schemas import CameraIntrinsics, LandmarkPoint, UAVTelemetry


@dataclass(frozen=True)
class WorldObject:
    obj_id: str
    class_name: str  # person | vehicle | building | landmark
    lat: float
    lon: float
    width_m: float
    length_m: float
    color_bgr: tuple[int, int, int]
    label: str = ""


def _wgs84_to_local_enu(
    lat: float, lon: float, origin_lat: float, origin_lon: float
) -> tuple[float, float]:
    wgs84 = CRS.from_epsg(4326)
    aeqd = CRS.from_proj4(
        f"+proj=aeqd +lat_0={origin_lat} +lon_0={origin_lon} +datum=WGS84 +units=m +no_defs"
    )
    t = Transformer.from_crs(wgs84, aeqd, always_xy=True)
    e, n = t.transform(lon, lat)
    return float(e), float(n)


def _local_enu_to_wgs84(
    east_m: float, north_m: float, origin_lat: float, origin_lon: float
) -> tuple[float, float]:
    wgs84 = CRS.from_epsg(4326)
    aeqd = CRS.from_proj4(
        f"+proj=aeqd +lat_0={origin_lat} +lon_0={origin_lon} +datum=WGS84 +units=m +no_defs"
    )
    t = Transformer.from_crs(aeqd, wgs84, always_xy=True)
    lon, lat = t.transform(east_m, north_m)
    return round(float(lat), 7), round(float(lon), 7)


def _project_world_to_pixel(
    east_m: float,
    north_m: float,
    uav_east_m: float,
    uav_north_m: float,
    telem: UAVTelemetry,
    georef: Georeferencer,
) -> tuple[float, float] | None:
    """Project a ground point (east_m, north_m, z=0) into UAV image pixel (u, v)."""
    vec_enu = np.array(
        [east_m - uav_east_m, north_m - uav_north_m, -telem.rel_alt_m], dtype=np.float64
    )
    r_cam_enu = georef.cam_to_enu_matrix(telem, use_attitude=True)
    vec_cam = r_cam_enu.T @ vec_enu
    if vec_cam[2] <= 1.0:
        return None
    xn = vec_cam[0] / vec_cam[2]
    yn = vec_cam[1] / vec_cam[2]
    u = georef.intrinsics.fx * xn + georef.intrinsics.cx
    v = georef.intrinsics.fy * yn + georef.intrinsics.cy
    if 0 <= u < georef.intrinsics.width and 0 <= v < georef.intrinsics.height:
        return float(u), float(v)
    return None


def generate_sample_mission(output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Generate a complete, realistic UAV + Satellite + GIS flood mission dataset."""
    rng = np.random.default_rng(seed)
    sample_dir = output_dir / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Mission origin: Chennai Cyclone Michaung 2023 (Velachery / Pallikaranai Marsh, Tamil Nadu)
    origin_lat, origin_lon = 12.9750, 80.2210
    start_time = datetime(2023, 12, 4, 7, 30, 0, tzinfo=UTC)

    intrinsics = CameraIntrinsics(
        fx=920.0,
        fy=920.0,
        cx=640.0,
        cy=360.0,
        width=1280,
        height=720,
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    georef = Georeferencer(intrinsics)

    # Define 4 operational Chennai zones in local ENU (meters from origin)
    zones: list[dict[str, Any]] = [
        {
            "zone_id": "Z1",
            "zone_name": "Velachery (Ward 177)",
            "center_enu": (-45.0, 35.0),
            "radius_m": 45.0,
            "population_exposed": 480,
            "critical_facilities_count": 1,
        },
        {
            "zone_id": "Z2",
            "zone_name": "Pallikaranai Marsh Edge (Ward 189)",
            "center_enu": (50.0, 30.0),
            "radius_m": 40.0,
            "population_exposed": 290,
            "critical_facilities_count": 0,
        },
        {
            "zone_id": "Z3",
            "zone_name": "Adyar Canal Bank (Ward 174)",
            "center_enu": (-35.0, -45.0),
            "radius_m": 40.0,
            "population_exposed": 210,
            "critical_facilities_count": 1,
        },
        {
            "zone_id": "Z4",
            "zone_name": "Saidapet Corridor (Ward 140)",
            "center_enu": (55.0, -40.0),
            "radius_m": 40.0,
            "population_exposed": 120,
            "critical_facilities_count": 0,
        },
    ]

    # Ground-truth objects across all 8 classes
    objects: list[WorldObject] = []

    # Buildings (10 structures across zones)
    building_coords = [
        ("B01", -60, 45, 12, 9),
        ("B02", -35, 50, 14, 10),
        ("B03", -50, 20, 10, 8),
        ("B04", 42, 42, 13, 10),
        ("B05", 62, 22, 11, 9),
        ("B06", -45, -35, 16, 11),
        ("B07", -22, -52, 12, 9),
        ("B08", 48, -32, 15, 10),
        ("B09", 68, -48, 12, 8),
        ("B10", 5, 5, 11, 9),
    ]
    for bid, e, n, w, length in building_coords:
        lat, lon = _local_enu_to_wgs84(e, n, origin_lat, origin_lon)
        objects.append(WorldObject(bid, "building", lat, lon, w, length, (70, 95, 185), bid))

    # Multi-class vehicles & boats (BGR colors tuned for 8-class detector)
    multi_vehicles = [
        ("TW01", "two_wheeler", -24, 28, 2.2, 1.2, (220, 180, 30)),
        ("TW02", "two_wheeler", 28, 24, 2.2, 1.2, (220, 180, 30)),
        ("AR01", "auto_rickshaw", 48, 12, 3.0, 1.8, (0, 215, 255)),
        ("AR02", "auto_rickshaw", -18, -28, 3.0, 1.8, (0, 215, 255)),
        ("CAR01", "car", 35, -20, 4.2, 2.2, (0, 159, 230)),
        ("CAR02", "car", 12, 42, 4.2, 2.2, (0, 159, 230)),
        ("BUS01", "bus", 60, -25, 8.2, 2.8, (200, 60, 180)),
        ("TRK01", "truck", -55, 5, 6.8, 2.6, (60, 185, 60)),
        ("BOAT01", "boat", -42, 46, 5.2, 2.2, (245, 245, 245)),
        ("BOAT02", "boat", -20, 18, 5.2, 2.2, (245, 245, 245)),
    ]
    for vid, vcls, e, n, vw, vl, vbgr in multi_vehicles:
        lat, lon = _local_enu_to_wgs84(e, n, origin_lat, origin_lon)
        objects.append(WorldObject(vid, vcls, lat, lon, vw, vl, vbgr, vid))

    # People (16 people: concentrated in Z1 and Z2)
    people_coords = [
        ("P01", -48, 38),
        ("P02", -44, 41),
        ("P03", -40, 34),
        ("P04", -52, 28),
        ("P05", -36, 32),
        ("P06", -46, 25),
        ("P07", -32, 40),
        ("P08", 46, 32),
        ("P09", 52, 28),
        ("P10", 48, 22),
        ("P11", 56, 36),
        ("P12", -34, -40),
        ("P13", -30, -46),
        ("P14", -40, -48),
        ("P15", 52, -38),
        ("P16", 10, 12),
    ]
    for pid, e, n in people_coords:
        lat, lon = _local_enu_to_wgs84(e, n, origin_lat, origin_lon)
        objects.append(WorldObject(pid, "person", lat, lon, 1.4, 1.4, (45, 70, 240), pid))

    # Irregular natural river-meander flood polygon in local ENU (covers Z1 heavily, Z2 partially)
    flood_poly_enu = [
        (-95.0, 82.0),
        (-30.0, 86.0),
        (22.0, 74.0),
        (36.0, 48.0),
        (42.0, 26.0),
        (24.0, 6.0),
        (6.0, -8.0),
        (-28.0, -18.0),
        (-62.0, -6.0),
        (-92.0, 12.0),
        (-95.0, 82.0),
    ]
    flood_poly_wgs84 = [
        list(_local_enu_to_wgs84(e, n, origin_lat, origin_lon))[::-1]  # [lon, lat]
        for e, n in flood_poly_enu
    ]

    # UAV flight path: 90 frames (3 seconds @ 30 fps) sweeping across the disaster zone
    num_frames = 90
    fps = 30.0
    video_path = sample_dir / "uav_mission.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (intrinsics.width, intrinsics.height))

    true_telemetries: list[UAVTelemetry] = []
    noisy_telemetries: list[UAVTelemetry] = []
    gt_annotations: dict[int, list[dict[str, Any]]] = {}

    for f in range(num_frames):
        t_frac = f / max(1, num_frames - 1)
        uav_e = -50.0 + 100.0 * t_frac
        uav_n = 15.0 * math.sin(t_frac * math.pi)
        alt_m = 95.0 + 2.0 * math.sin(t_frac * 2.0 * math.pi)
        yaw_deg = 8.0 * math.sin(t_frac * math.pi)
        pitch_deg = 3.5 * math.cos(t_frac * 2.0 * math.pi)
        roll_deg = -2.5 * math.sin(t_frac * 3.0 * math.pi)
        g_pitch = -86.0  # slight forward oblique

        uav_lat, uav_lon = _local_enu_to_wgs84(uav_e, uav_n, origin_lat, origin_lon)
        ts = (start_time + timedelta(seconds=f / fps)).isoformat().replace("+00:00", "Z")

        true_t = UAVTelemetry(
            frame=f,
            timestamp_utc=ts,
            lat=uav_lat,
            lon=uav_lon,
            rel_alt_m=round(alt_m, 3),
            yaw_deg=round(yaw_deg, 3),
            pitch_deg=round(pitch_deg, 3),
            roll_deg=round(roll_deg, 3),
            gimbal_pitch_deg=g_pitch,
            gimbal_yaw_deg=0.0,
            gimbal_roll_deg=0.0,
            gnss_constellation="GPS",
            hdop=1.1,
            fix_accuracy_m=0.0,
            source="uav_telemetry",
        )
        true_telemetries.append(true_t)

        # Add realistic GNSS (±1.4 m) and attitude (±0.35 deg) sensor noise to recorded telemetry
        noisy_lat, noisy_lon = _local_enu_to_wgs84(
            uav_e + float(rng.normal(0, 1.2)),
            uav_n + float(rng.normal(0, 1.2)),
            origin_lat,
            origin_lon,
        )
        noisy_t = UAVTelemetry(
            frame=f,
            timestamp_utc=ts,
            lat=noisy_lat,
            lon=noisy_lon,
            rel_alt_m=round(alt_m + float(rng.normal(0, 0.4)), 3),
            yaw_deg=round(yaw_deg + float(rng.normal(0, 0.35)), 3),
            pitch_deg=round(pitch_deg + float(rng.normal(0, 0.25)), 3),
            roll_deg=round(roll_deg + float(rng.normal(0, 0.25)), 3),
            gimbal_pitch_deg=round(g_pitch + float(rng.normal(0, 0.2)), 3),
            gimbal_yaw_deg=0.0,
            gimbal_roll_deg=0.0,
            gnss_constellation="GPS",
            hdop=1.1,
            fix_accuracy_m=1.7,
            source="uav_telemetry",
        )
        noisy_telemetries.append(noisy_t)

        # Render synthetic aerial frame using TRUE telemetry
        frame_img = np.full((intrinsics.height, intrinsics.width, 3), (62, 82, 58), dtype=np.uint8)
        # Subtle terrain texture
        noise = rng.integers(
            -6, 7, size=(intrinsics.height // 4, intrinsics.width // 4, 3), dtype=np.int16
        )
        noise_up = cv2.resize(noise.astype(np.float32), (intrinsics.width, intrinsics.height))
        frame_img = np.clip(frame_img.astype(np.float32) + noise_up, 0, 255).astype(np.uint8)

        # Draw flood water polygon on ground
        flood_pts = []
        for fe, fn in flood_poly_enu[:-1]:
            px = _project_world_to_pixel(fe, fn, uav_e, uav_n, true_t, georef)
            if px is not None:
                flood_pts.append([int(px[0]), int(px[1])])
        if len(flood_pts) >= 3:
            cv2.fillPoly(frame_img, [np.array(flood_pts, dtype=np.int32)], (115, 88, 42))

        # Draw roads
        road_segments_enu = [
            ((-85, 25), (85, 25)),
            ((-85, -30), (85, -30)),
            ((0, -80), (0, 80)),
            ((45, -75), (45, 75)),
        ]
        for (e1, n1), (e2, n2) in road_segments_enu:
            p1 = _project_world_to_pixel(e1, n1, uav_e, uav_n, true_t, georef)
            p2 = _project_world_to_pixel(e2, n2, uav_e, uav_n, true_t, georef)
            if p1 and p2:
                cv2.line(
                    frame_img,
                    (int(p1[0]), int(p1[1])),
                    (int(p2[0]), int(p2[1])),
                    (92, 95, 98),
                    18,
                )

        # Draw objects & record ground-truth boxes
        frame_gt: list[dict[str, Any]] = []
        px_per_m = intrinsics.fx / alt_m
        for obj in objects:
            oe, on = _wgs84_to_local_enu(obj.lat, obj.lon, origin_lat, origin_lon)
            center = _project_world_to_pixel(oe, on, uav_e, uav_n, true_t, georef)
            if center is None:
                continue
            cu, cv_ = center
            hw = max(6, int(0.5 * obj.width_m * px_per_m))
            hh = max(6, int(0.5 * obj.length_m * px_per_m))
            x1, y1 = max(0, int(cu - hw)), max(0, int(cv_ - hh))
            x2, y2 = (
                min(intrinsics.width - 1, int(cu + hw)),
                min(intrinsics.height - 1, int(cv_ + hh)),
            )
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            if obj.class_name == "building":
                cv2.rectangle(frame_img, (x1, y1), (x2, y2), obj.color_bgr, -1)
                cv2.rectangle(frame_img, (x1, y1), (x2, y2), (220, 225, 235), 2)
            elif obj.class_name != "person":
                cv2.rectangle(frame_img, (x1, y1), (x2, y2), obj.color_bgr, -1)
                cv2.rectangle(frame_img, (x1, y1), (x2, y2), (30, 30, 30), 1)
            else:
                cv2.circle(frame_img, (int(cu), int(cv_)), max(5, hw), obj.color_bgr, -1)
                cv2.circle(frame_img, (int(cu), int(cv_)), max(5, hw), (255, 255, 255), 1)

            frame_gt.append(
                {
                    "obj_id": obj.obj_id,
                    "class": obj.class_name,
                    "bbox_px": [x1, y1, x2, y2],
                    "true_lat": obj.lat,
                    "true_lon": obj.lon,
                }
            )
        gt_annotations[f] = frame_gt
        writer.write(frame_img)

    writer.release()

    # Save telemetry CSV
    telem_csv = sample_dir / "telemetry.csv"
    with telem_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(UAVTelemetry.model_fields.keys())
        csv_writer = csv.DictWriter(fh, fieldnames=fieldnames)
        csv_writer.writeheader()
        for t in noisy_telemetries:
            csv_writer.writerow(t.model_dump())

    # Save intrinsics
    (sample_dir / "camera_intrinsics.json").write_text(
        intrinsics.model_dump_json(indent=2), encoding="utf-8"
    )

    # Save 15 landmarks across frames for Deliverable 6 evaluation
    landmarks: list[LandmarkPoint] = []
    candidate_frames = [5, 15, 25, 35, 45, 55, 65, 75, 85]
    lm_idx = 1
    for cf in candidate_frames:
        for ann in gt_annotations.get(cf, []):
            if ann["class"] != "person" and lm_idx <= 15:
                x1, y1, x2, y2 = ann["bbox_px"]
                landmarks.append(
                    LandmarkPoint(
                        landmark_id=f"LM{lm_idx:02d}",
                        name=f"Landmark {ann['obj_id']} (f{cf})",
                        frame=cf,
                        u_px=round(0.5 * (x1 + x2), 2),
                        v_px=round(0.5 * (y1 + y2), 2),
                        true_lat=ann["true_lat"],
                        true_lon=ann["true_lon"],
                    )
                )
                lm_idx += 1
    (sample_dir / "landmarks.json").write_text(
        json.dumps([lm.model_dump() for lm in landmarks], indent=2), encoding="utf-8"
    )

    # Save ground-truth frame annotations for detector evaluation (mAP50)
    (sample_dir / "gt_annotations.json").write_text(
        json.dumps(gt_annotations, indent=2), encoding="utf-8"
    )

    # Generate pre/post Sentinel-1 SAR backscatter (dB) rasters (128x128 over [-100..100]m)
    from shapely.geometry import Point as ShapelyPoint
    from shapely.geometry import Polygon as ShapelyPolygon

    flood_shape_enu = ShapelyPolygon(flood_poly_enu)
    sar_size = 128
    pre_sar = rng.normal(-9.5, 1.4, size=(sar_size, sar_size)).astype(np.float32)
    post_sar = pre_sar.copy()
    for r in range(sar_size):
        for c in range(sar_size):
            east = -100.0 + (c / (sar_size - 1)) * 200.0
            north = 100.0 - (r / (sar_size - 1)) * 200.0
            if flood_shape_enu.contains(ShapelyPoint(east, north)):
                post_sar[r, c] = rng.normal(-19.5, 1.2)  # specular water drop in dB
    np.save(sample_dir / "sat_pre_sar.npy", pre_sar)
    np.save(sample_dir / "sat_post_sar.npy", post_sar)

    # Save visual PNGs of pre/post satellite for Gemini DamageAgent
    pre_vis = np.clip((pre_sar + 25.0) * 10.0, 0, 255).astype(np.uint8)
    post_vis = np.clip((post_sar + 25.0) * 10.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(sample_dir / "sat_pre.png"), cv2.cvtColor(pre_vis, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(str(sample_dir / "sat_post.png"), cv2.cvtColor(post_vis, cv2.COLOR_GRAY2BGR))

    # Build GIS Context (OSM-like road graph, facilities, zones, buildings)
    road_nodes = {
        "N_NW": _local_enu_to_wgs84(-80, 25, origin_lat, origin_lon),
        "N_C1": _local_enu_to_wgs84(0, 25, origin_lat, origin_lon),
        "N_NE": _local_enu_to_wgs84(45, 25, origin_lat, origin_lon),
        "N_E1": _local_enu_to_wgs84(80, 25, origin_lat, origin_lon),
        "N_SW": _local_enu_to_wgs84(-80, -30, origin_lat, origin_lon),
        "N_C2": _local_enu_to_wgs84(0, -30, origin_lat, origin_lon),
        "N_SE": _local_enu_to_wgs84(45, -30, origin_lat, origin_lon),
        "N_E2": _local_enu_to_wgs84(80, -30, origin_lat, origin_lon),
        "N_N0": _local_enu_to_wgs84(0, 75, origin_lat, origin_lon),
        "N_S0": _local_enu_to_wgs84(0, -75, origin_lat, origin_lon),
        "N_S1": _local_enu_to_wgs84(45, -75, origin_lat, origin_lon),
    }
    road_edges = [
        ("N_NW", "N_C1"),
        ("N_C1", "N_NE"),
        ("N_NE", "N_E1"),
        ("N_SW", "N_C2"),
        ("N_C2", "N_SE"),
        ("N_SE", "N_E2"),
        ("N_N0", "N_C1"),
        ("N_C1", "N_C2"),
        ("N_C2", "N_S0"),
        ("N_NE", "N_SE"),
        ("N_SE", "N_S1"),
    ]
    facilities = [
        {
            "id": "FAC_CHN_HOSP_1",
            "name": "Velachery Government Hospital",
            "type": "hospital",
            "node_id": "N_S1",
            "lat": road_nodes["N_S1"][0],
            "lon": road_nodes["N_S1"][1],
        },
        {
            "id": "FAC_CHN_SHELTER_1",
            "name": "Adyar Corporation Relief Centre",
            "type": "shelter",
            "node_id": "N_S0",
            "lat": road_nodes["N_S0"][0],
            "lon": road_nodes["N_S0"][1],
        },
    ]

    zones_geo = []
    for z in zones:
        ze, zn = z["center_enu"]
        zlat, zlon = _local_enu_to_wgs84(ze, zn, origin_lat, origin_lon)
        zones_geo.append(
            {
                "zone_id": z["zone_id"],
                "zone_name": z["zone_name"],
                "lat": zlat,
                "lon": zlon,
                "radius_m": z["radius_m"],
                "population_exposed": z["population_exposed"],
                "critical_facilities_count": z["critical_facilities_count"],
            }
        )

    gis_context = {
        "mission_id": "CHENNAI_MICHAUNG_2023",
        "origin": {"lat": origin_lat, "lon": origin_lon},
        "sar_bounds": {
            "min_lat": _local_enu_to_wgs84(-100, -100, origin_lat, origin_lon)[0],
            "max_lat": _local_enu_to_wgs84(100, 100, origin_lat, origin_lon)[0],
            "min_lon": _local_enu_to_wgs84(-100, -100, origin_lat, origin_lon)[1],
            "max_lon": _local_enu_to_wgs84(100, 100, origin_lat, origin_lon)[1],
        },
        "true_flood_polygon_wgs84": flood_poly_wgs84,
        "road_nodes": {k: {"lat": v[0], "lon": v[1]} for k, v in road_nodes.items()},
        "road_edges": road_edges,
        "facilities": facilities,
        "zones": zones_geo,
        "buildings": [
            {"id": o.obj_id, "lat": o.lat, "lon": o.lon}
            for o in objects
            if o.class_name == "building"
        ],
    }
    (sample_dir / "gis_context.json").write_text(
        json.dumps(gis_context, indent=2), encoding="utf-8"
    )

    manifest = {
        "mission_id": "CHENNAI_MICHAUNG_2023",
        "data_provenance": "Synthetic physically-projected Chennai Michaung 2023 UAV mission + simulated Sentinel-1 SAR + OSM-compatible GIS graph",
        "disclaimer": "Telemetry includes simulated GNSS (±1.2m) and attitude (±0.35deg) noise; all coordinates are WGS84.",
        "files": {
            "uav_video": "sample/uav_mission.mp4",
            "telemetry": "sample/telemetry.csv",
            "intrinsics": "sample/camera_intrinsics.json",
            "landmarks": "sample/landmarks.json",
            "sat_pre_sar": "sample/sat_pre_sar.npy",
            "sat_post_sar": "sample/sat_post_sar.npy",
            "gis_context": "sample/gis_context.json",
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
