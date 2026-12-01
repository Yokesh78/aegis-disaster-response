"""Chennai region config loader, OSM Overpass hospital/shelter query, and relief_centres.csv merger."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import requests
import yaml


def load_chennai_config(yaml_path: Path) -> dict[str, Any]:
    """Load config/chennai.yaml."""
    return dict(yaml.safe_load(yaml_path.read_text(encoding="utf-8")))


def _fallback_chennai_facilities() -> list[dict[str, Any]]:
    """Chennai-only offline fallback facilities inside Velachery/Adyar/Saidapet."""
    return [
        {
            "id": "FAC_CHN_HOSP_1",
            "name": "Velachery Government Hospital",
            "type": "hospital",
            "lat": 12.9742,
            "lon": 80.2218,
            "source": "chennai_offline_cache",
        },
        {
            "id": "FAC_CHN_SHELTER_1",
            "name": "Velachery Corporation Relief Centre",
            "type": "shelter",
            "lat": 12.9744,
            "lon": 80.2210,
            "source": "chennai_offline_cache",
        },
        {
            "id": "FAC_CHN_HOSP_2",
            "name": "Adyar Medical & Triage Centre",
            "type": "hospital",
            "lat": 12.9760,
            "lon": 80.2225,
            "source": "chennai_offline_cache",
        },
    ]


def fetch_chennai_facilities_overpass(
    bbox: dict[str, float],
    cache_path: Path,
    relief_csv_path: Path | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Query OSM Overpass for hospitals/shelters in Chennai bbox, with cache & relief_centres.csv merge."""
    facilities: list[dict[str, Any]] = []
    source_used = "chennai_offline_cache"

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("facilities"):
                facilities = cached["facilities"]
                source_used = cached.get("source", "osm_overpass_cache")
        except json.JSONDecodeError:
            pass

    if not facilities:
        query = (
            f"[out:json][timeout:5];("
            f'node["amenity"="hospital"]({bbox["min_lat"]},{bbox["min_lon"]},{bbox["max_lat"]},{bbox["max_lon"]});'
            f'node["social_facility"="shelter"]({bbox["min_lat"]},{bbox["min_lon"]},{bbox["max_lat"]},{bbox["max_lon"]});'
            f");out body 25;"
        )
        try:
            resp = requests.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
                timeout=timeout_s,
            )
            if resp.status_code == 200:
                elems = resp.json().get("elements", [])
                for el in elems:
                    tags = el.get("tags", {})
                    name = tags.get("name")
                    if not name:
                        continue
                    ftype = "hospital" if tags.get("amenity") == "hospital" else "shelter"
                    facilities.append(
                        {
                            "id": f"OSM_{el['id']}",
                            "name": name,
                            "type": ftype,
                            "lat": float(el["lat"]),
                            "lon": float(el["lon"]),
                            "source": "osm_overpass",
                        }
                    )
                if facilities:
                    source_used = "osm_overpass"
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"source": source_used, "facilities": facilities}, indent=2),
                        encoding="utf-8",
                    )
        except Exception:
            pass

    if not facilities:
        facilities = _fallback_chennai_facilities()

    # Merge user-supplied relief_centres.csv rows if present
    custom_count = 0
    if relief_csv_path is not None and relief_csv_path.exists():
        with relief_csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rid = (row.get("id") or "").strip()
                if not rid or rid.startswith("#"):
                    continue
                facilities.append(
                    {
                        "id": rid,
                        "name": row.get("name", rid).strip(),
                        "type": row.get("type", "shelter").strip(),
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                        "source": row.get("source", "relief_centres_csv").strip(),
                    }
                )
                custom_count += 1

    return {
        "source": source_used,
        "overpass_count": len(facilities) - custom_count,
        "custom_relief_centres_count": custom_count,
        "facilities": facilities,
    }
