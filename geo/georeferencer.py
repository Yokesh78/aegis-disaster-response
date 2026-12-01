"""Deterministic UAV pixel-to-WGS84 georeferencing using intrinsics, attitude, and GNSS."""

from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np
from pyproj import CRS, Transformer

from schemas import CameraIntrinsics, GeorefErrorMetrics, LandmarkPoint, UAVTelemetry


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class Georeferencer:
    """Projects image pixels (u, v) onto the ground plane and converts to WGS84 (lat, lon)."""

    # Nominal forward camera (X=right, Y=down, Z=forward) -> Body (X=right, Y=forward, Z=up)
    _R_CAM0_TO_BODY = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    def __init__(self, intrinsics: CameraIntrinsics, yaw_offset_deg: float = 0.0) -> None:
        self.intrinsics = intrinsics
        self.yaw_offset_deg = yaw_offset_deg
        self.K = np.array(
            [
                [intrinsics.fx, 0.0, intrinsics.cx],
                [0.0, intrinsics.fy, intrinsics.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.dist = np.array(intrinsics.dist_coeffs, dtype=np.float64)
        self._wgs84 = CRS.from_epsg(4326)

    def undistort_to_cam_ray(self, u: float, v: float) -> np.ndarray:
        """Undistort pixel (u, v) and return unit ray vector in the camera frame."""
        pts = np.array([[[u, v]]], dtype=np.float64)
        undist = cv2.undistortPoints(pts, self.K, self.dist)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        ray = np.array([xn, yn, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)

    def cam_to_enu_matrix(
        self, telemetry: UAVTelemetry, use_attitude: bool = True
    ) -> np.ndarray:
        """Compute 3x3 rotation matrix from camera frame to local ENU frame."""
        if use_attitude:
            g_pitch = math.radians(telemetry.gimbal_pitch_deg)
            g_roll = math.radians(telemetry.gimbal_roll_deg)
            g_yaw = math.radians(telemetry.gimbal_yaw_deg)
            a_pitch = math.radians(telemetry.pitch_deg)
            a_roll = math.radians(telemetry.roll_deg)
        else:
            # Ablation mode: assume pure nadir without airframe pitch/roll or gimbal tilt
            g_pitch = math.radians(-90.0)
            g_roll = 0.0
            g_yaw = 0.0
            a_pitch = 0.0
            a_roll = 0.0

        yaw_rad = math.radians(telemetry.yaw_deg + self.yaw_offset_deg)

        # Gimbal orientation relative to nominal forward camera
        r_gimbal = _rot_y(-g_yaw) @ _rot_z(g_roll) @ _rot_x(g_pitch)
        # Airframe attitude in body frame (X=right, Y=forward, Z=up)
        r_airframe = _rot_x(a_pitch) @ _rot_y(a_roll)
        # Yaw CW from North around Up (+Z_enu) is -yaw_rad in standard RH Z rotation
        r_heading = _rot_z(-yaw_rad)

        res: np.ndarray = r_heading @ r_airframe @ self._R_CAM0_TO_BODY @ r_gimbal
        return res

    def pixel_to_enu(
        self,
        u: float,
        v: float,
        telemetry: UAVTelemetry,
        use_attitude: bool = True,
    ) -> tuple[float, float]:
        """Project pixel (u, v) to (east_m, north_m) relative to UAV GNSS position."""
        ray_cam = self.undistort_to_cam_ray(u, v)
        r_cam_enu = self.cam_to_enu_matrix(telemetry, use_attitude=use_attitude)
        ray_enu = r_cam_enu @ ray_cam

        if ray_enu[2] >= -1e-4:
            raise ValueError(
                f"Camera ray points at or above horizon (dz={ray_enu[2]:.4f}); "
                "cannot intersect ground plane."
            )

        scale = -telemetry.rel_alt_m / float(ray_enu[2])
        east_m = scale * float(ray_enu[0])
        north_m = scale * float(ray_enu[1])
        return east_m, north_m

    def pixel_to_wgs84(
        self,
        u: float,
        v: float,
        telemetry: UAVTelemetry,
        use_attitude: bool = True,
    ) -> tuple[float, float]:
        """Project pixel (u, v) to (lat, lon) in WGS84."""
        east_m, north_m = self.pixel_to_enu(u, v, telemetry, use_attitude=use_attitude)
        local_aeqd = CRS.from_proj4(
            f"+proj=aeqd +lat_0={telemetry.lat} +lon_0={telemetry.lon} +datum=WGS84 +units=m +no_defs"
        )
        transformer = Transformer.from_crs(local_aeqd, self._wgs84, always_xy=True)
        lon, lat = transformer.transform(east_m, north_m)
        return round(float(lat), 7), round(float(lon), 7)


def evaluate_landmarks(
    georef: Georeferencer,
    landmarks: Iterable[LandmarkPoint],
    telemetry_by_frame: dict[int, UAVTelemetry],
) -> GeorefErrorMetrics:
    """Evaluate georeferencing positional error against ground-truth landmarks."""
    errors: list[float] = []
    ablation_errors: list[float] = []
    per_landmark: list[dict[str, object]] = []

    for lm in landmarks:
        telem = telemetry_by_frame.get(lm.frame)
        if telem is None:
            continue
        est_lat, est_lon = georef.pixel_to_wgs84(lm.u_px, lm.v_px, telem, use_attitude=True)
        err_m = haversine_m(est_lat, est_lon, lm.true_lat, lm.true_lon)
        errors.append(err_m)

        ab_lat, ab_lon = georef.pixel_to_wgs84(lm.u_px, lm.v_px, telem, use_attitude=False)
        ab_err_m = haversine_m(ab_lat, ab_lon, lm.true_lat, lm.true_lon)
        ablation_errors.append(ab_err_m)

        per_landmark.append(
            {
                "landmark_id": lm.landmark_id,
                "name": lm.name,
                "frame": lm.frame,
                "est_lat": est_lat,
                "est_lon": est_lon,
                "true_lat": lm.true_lat,
                "true_lon": lm.true_lon,
                "error_m": round(err_m, 3),
                "no_attitude_error_m": round(ab_err_m, 3),
            }
        )

    if not errors:
        raise ValueError("No valid landmarks matched available telemetry frames.")

    arr = np.array(errors, dtype=np.float64)
    within_10 = int(np.sum(arr <= 10.0))
    mean_err = float(np.mean(arr))

    return GeorefErrorMetrics(
        sample_size=len(errors),
        mean_error_m=round(mean_err, 3),
        median_error_m=round(float(np.median(arr)), 3),
        rmse_m=round(float(np.sqrt(np.mean(arr**2))), 3),
        p90_error_m=round(float(np.percentile(arr, 90)), 3),
        max_error_m=round(float(np.max(arr)), 3),
        within_10m_count=within_10,
        within_10m_pct=round(100.0 * within_10 / len(errors), 2),
        passes_10m_target=mean_err <= 10.0,
        ablation_no_attitude_mean_m=round(float(np.mean(ablation_errors)), 3),
        per_landmark_errors_m=per_landmark,
    )
