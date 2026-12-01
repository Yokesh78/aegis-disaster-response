"""Bilingual (English + Tamil) field summary generator with strict number validation, plus KML & GPX export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from schemas import ResponsePlan

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _extract_plan_numbers(plan: ResponsePlan) -> set[str]:
    """Collect all numeric values present in plan.json as normalized strings."""
    raw = plan.model_dump()
    found: set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            found.add(str(obj))
            if isinstance(obj, float) and obj.is_integer():
                found.add(str(int(obj)))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(raw)
    for text_id in [plan.mission_id] + [r.zone_name for r in plan.recommendations] + [r.zone_id for r in plan.recommendations]:
        for tok in _NUM_RE.findall(text_id):
            found.add(tok)
    return found


def validate_summary_numbers(text: str, plan: ResponsePlan) -> tuple[bool, list[str]]:
    """Verify every number in `text` exists in `plan.json`."""
    allowed = _extract_plan_numbers(plan)
    tokens = _NUM_RE.findall(text)
    unknown = [tok for tok in tokens if tok not in allowed]
    return len(unknown) == 0, unknown


def generate_field_summaries(plan: ResponsePlan, out_path: Path | None = None) -> dict[str, Any]:
    """Generate English & Tamil field summaries strictly from plan.json and validate all numbers."""
    top = plan.recommendations[0] if plan.recommendations else None
    en_lines = [
        f"Mission {plan.mission_id}: {plan.total_people_detected} people, "
        f"{plan.total_vehicles_detected} vehicles, and {plan.total_buildings_detected} buildings detected.",
        f"Flood impact: {plan.flooded_buildings_total} flooded buildings and "
        f"{plan.blocked_road_segments_total} blocked road segments.",
    ]
    ta_lines = [
        f"திட்டம் {plan.mission_id}: {plan.total_people_detected} நபர்கள், "
        f"{plan.total_vehicles_detected} வாகனங்கள், {plan.total_buildings_detected} கட்டிடங்கள் கண்டறியப்பட்டன.",
        f"வெள்ள பாதிப்பு: {plan.flooded_buildings_total} கட்டிடங்கள் மற்றும் "
        f"{plan.blocked_road_segments_total} சாலைகள் பாதிக்கப்பட்டுள்ளன.",
    ]

    if top is not None:
        eta_str = f"{top.eta_minutes} min" if top.eta_minutes is not None else "N/A"
        eta_ta = f"{top.eta_minutes} நிமிடம்" if top.eta_minutes is not None else "தகவல் இல்லை"
        en_lines.append(
            f"Priority #{top.rank}: {top.zone_name} ({top.zone_id}), score {top.priority_score}, "
            f"access {top.accessibility_status}, nearest facility {top.nearest_facility}, ETA {eta_str}."
        )
        ta_lines.append(
            f"முன்னுரிமை #{top.rank}: {top.zone_name} ({top.zone_id}), மதிப்பெண் {top.priority_score}, "
            f"அணுகல் {top.accessibility_status}, அருகிலுள்ள மையம் {top.nearest_facility}, ETA {eta_ta}."
        )

    en_text = " ".join(en_lines)
    ta_text = " ".join(ta_lines)
    en_ok, en_bad = validate_summary_numbers(en_text, plan)
    ta_ok, ta_bad = validate_summary_numbers(ta_text, plan)

    payload = {
        "mission_id": plan.mission_id,
        "english": en_text,
        "tamil": ta_text,
        "numbers_validated": en_ok and ta_ok,
        "unmatched_numbers": {"english": en_bad, "tamil": ta_bad},
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def export_plan_kml(
    plan: ResponsePlan, zones: list[dict[str, Any]], out_path: Path
) -> Path:
    """Export ranked zones and response routes to OGC KML."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zone_lookup = {z["zone_id"]: z for z in zones}
    placemarks: list[str] = []

    for rec in plan.recommendations:
        z = zone_lookup.get(rec.zone_id)
        if z:
            placemarks.append(
                f"  <Placemark>\n"
                f"    <name>#{rec.rank} {escape(rec.zone_name)} ({rec.priority_score})</name>\n"
                f"    <description>{escape(rec.rationale)}</description>\n"
                f"    <Point><coordinates>{z['lon']},{z['lat']},0</coordinates></Point>\n"
                f"  </Placemark>"
            )
        if rec.route_coords and len(rec.route_coords) >= 2:
            coord_str = " ".join(f"{lon},{lat},0" for lat, lon in rec.route_coords)
            placemarks.append(
                f"  <Placemark>\n"
                f"    <name>Route to {escape(rec.zone_name)}</name>\n"
                f"    <LineString><coordinates>{coord_str}</coordinates></LineString>\n"
                f"  </Placemark>"
            )

    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "<Document>\n"
        f"  <name>{escape(plan.mission_id)}</name>\n"
        + "\n".join(placemarks)
        + "\n</Document>\n</kml>\n"
    )
    out_path.write_text(kml, encoding="utf-8")
    return out_path


def export_plan_gpx(
    plan: ResponsePlan, zones: list[dict[str, Any]], out_path: Path
) -> Path:
    """Export ranked zones and response routes to GPX 1.1."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zone_lookup = {z["zone_id"]: z for z in zones}
    wpts: list[str] = []
    rtes: list[str] = []

    for rec in plan.recommendations:
        z = zone_lookup.get(rec.zone_id)
        if z:
            wpts.append(
                f'  <wpt lat="{z["lat"]}" lon="{z["lon"]}">\n'
                f"    <name>#{rec.rank} {escape(rec.zone_name)}</name>\n"
                f"    <desc>{escape(rec.rationale)}</desc>\n"
                f"  </wpt>"
            )
        if rec.route_coords and len(rec.route_coords) >= 2:
            pts = "\n".join(
                f'    <rtept lat="{lat}" lon="{lon}"></rtept>'
                for lat, lon in rec.route_coords
            )
            rtes.append(
                f"  <rte>\n"
                f"    <name>Route to {escape(rec.zone_name)}</name>\n"
                f"{pts}\n"
                f"  </rte>"
            )

    gpx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="AEGIS-Geo" xmlns="http://www.topografix.com/GPX/1/1">\n'
        + "\n".join(wpts)
        + "\n"
        + "\n".join(rtes)
        + "\n</gpx>\n"
    )
    out_path.write_text(gpx, encoding="utf-8")
    return out_path
