"""Generates Deliverable 4: interactive, accessible Emergency Operations Command map.html."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, mapping

from schemas import DetectionRecord, ResponsePlan, ToolTraceEvent, UAVTelemetry

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "map_template.html"


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    except json.JSONDecodeError:
        return None


def build_map_html(
    output_path: Path,
    records: list[DetectionRecord],
    flood_poly: Polygon,
    gis_context: dict[str, Any],
    impact: dict[str, Any],
    telemetries: list[UAVTelemetry],
    plan: ResponsePlan,
    trace_events: list[ToolTraceEvent],
) -> Path:
    """Build an interactive, keyboard-accessible Emergency Operations Command map.html."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_results = _load_optional_json(output_path.parent / "results.json")
    field_summary = _load_optional_json(output_path.parent / "field_summary.json")

    payload = {
        "origin": gis_context["origin"],
        "detections": [r.model_dump(by_alias=True) for r in records],
        "flood_geojson": mapping(flood_poly) if not flood_poly.is_empty else None,
        "uav_path": [[t.lat, t.lon] for t in telemetries[::2]],
        "uav_frames": [
            {
                "frame": t.frame,
                "lat": t.lat,
                "lon": t.lon,
                "alt": t.rel_alt_m,
                "ts": t.timestamp_utc,
            }
            for t in telemetries
        ],
        "zones": gis_context.get("zones", []),
        "road_nodes": gis_context["road_nodes"],
        "blocked_edges": impact["blocked_edges"],
        "passable_edges": impact["passable_edges"],
        "facilities": gis_context["facilities"],
        "plan": plan.model_dump(),
        "trace": [ev.model_dump() for ev in trace_events],
        "eval_results": eval_results,
        "field_summary": field_summary,
    }

    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__AEGIS_DATA_JSON__", json.dumps(payload))
    output_path.write_text(html, encoding="utf-8")
    return output_path
