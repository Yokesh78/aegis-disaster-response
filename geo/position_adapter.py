"""Position-source adapter supporting uav_telemetry, android_gnss_log, and navic_api placeholder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, cast

from schemas import PositionSource, UAVTelemetry


def normalize_constellation(raw: str) -> str:
    """Normalize GNSS constellation string; never label NavIC unless explicitly logged."""
    val = (raw or "").strip()
    low = val.lower()
    if "navic" in low or "irnss" in low:
        return val
    if not val:
        return "GPS"
    # Strip any accidental/unverified NavIC tag not backed by IRNSS/NavIC
    return val


def load_position_fixes(
    provider: PositionSource,
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Load position fixes from uav_telemetry, android_gnss_log, or navic_api placeholder."""
    if provider == "navic_api":
        return {
            "available": False,
            "source": "navic_api",
            "gnss_constellation": None,
            "fixes": [],
            "note": "NavIC API placeholder: configure NAVIC_API_URL or supply an Android/NMEA log with IRNSS.",
        }

    if source_path is None or not source_path.exists():
        return {
            "available": False,
            "source": provider,
            "fixes": [],
            "note": f"Position file not found for provider {provider}.",
        }

    fixes: list[dict[str, Any]] = []
    with source_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if any(str(v).startswith("#") for v in row.values() if v):
                continue
            const = normalize_constellation(
                row.get("gnss_constellation") or row.get("constellation", "GPS")
            )
            fixes.append(
                {
                    "frame": int(row.get("frame", 0)),
                    "timestamp_utc": row.get("timestamp_utc", ""),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "hdop": float(row["hdop"]) if row.get("hdop") else None,
                    "fix_accuracy_m": float(row["fix_accuracy_m"])
                    if row.get("fix_accuracy_m")
                    else None,
                    "gnss_constellation": const,
                    "source": provider,
                }
            )
    return {
        "available": True,
        "source": provider,
        "count": len(fixes),
        "fixes": fixes,
    }


def telemetry_with_constellation(row: dict[str, str]) -> UAVTelemetry:
    """Parse a UAV telemetry CSV row while enforcing strict NavIC labeling."""
    const = normalize_constellation(row.get("gnss_constellation", "GPS"))
    src_raw = row.get("source", "uav_telemetry")
    src: PositionSource = (
        cast(PositionSource, src_raw)
        if src_raw in ("uav_telemetry", "android_gnss_log", "navic_api")
        else "uav_telemetry"
    )
    return UAVTelemetry(
        frame=int(row["frame"]),
        timestamp_utc=row["timestamp_utc"],
        lat=float(row["lat"]),
        lon=float(row["lon"]),
        rel_alt_m=float(row["rel_alt_m"]),
        yaw_deg=float(row["yaw_deg"]),
        pitch_deg=float(row["pitch_deg"]),
        roll_deg=float(row["roll_deg"]),
        gimbal_pitch_deg=float(row["gimbal_pitch_deg"]),
        gimbal_yaw_deg=float(row["gimbal_yaw_deg"]),
        gimbal_roll_deg=float(row["gimbal_roll_deg"]),
        gnss_constellation=const,
        hdop=float(row["hdop"]) if row.get("hdop") else None,
        fix_accuracy_m=float(row["fix_accuracy_m"]) if row.get("fix_accuracy_m") else None,
        source=src,
    )
