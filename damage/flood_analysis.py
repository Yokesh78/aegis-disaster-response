"""Satellite SAR/optical flood extent extraction, GIS impact, and flood-aware routing."""

from __future__ import annotations

import math
from typing import Any

import cv2
import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from geo.georeferencer import haversine_m


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Compute Normalized Difference Water Index (NDWI) from Green and NIR bands."""
    g = green.astype(np.float32)
    n = nir.astype(np.float32)
    denom = g + n
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    return (g - n) / denom


def extract_sar_flood_polygon(
    pre_sar_db: np.ndarray,
    post_sar_db: np.ndarray,
    sar_bounds: dict[str, float],
) -> tuple[Polygon, np.ndarray]:
    """Extract flood extent polygon from pre/post Sentinel-1 SAR backscatter (dB).

    Uses backscatter drop (pre - post) combined with Otsu thresholding on the
    difference map, followed by morphological cleanup and contour vectorization.
    """
    diff_db = np.clip(pre_sar_db - post_sar_db, 0.0, 25.0)
    norm = np.clip((diff_db / 25.0) * 255.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = post_sar_db.shape[:2]
    min_lat, max_lat = sar_bounds["min_lat"], sar_bounds["max_lat"]
    min_lon, max_lon = sar_bounds["min_lon"], sar_bounds["max_lon"]

    def px_to_lonlat(col: float, row: float) -> tuple[float, float]:
        lon = min_lon + (col / max(1, w - 1)) * (max_lon - min_lon)
        lat = max_lat - (row / max(1, h - 1)) * (max_lat - min_lat)
        return float(lon), float(lat)

    best_poly = Polygon()
    best_area = 0.0
    for cnt in contours:
        if len(cnt) < 3:
            continue
        coords = [px_to_lonlat(float(pt[0][0]), float(pt[0][1])) for pt in cnt]
        coords.append(coords[0])
        poly = Polygon(coords).buffer(0).simplify(0.000025, preserve_topology=True)
        if poly.is_valid and poly.area > best_area:
            best_area = poly.area
            best_poly = poly

    return best_poly, mask


def intersect_flood_with_gis(
    flood_poly: Polygon,
    gis_context: dict[str, Any],
    detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Intersect flood polygon with buildings, roads, zones, and UAV detections."""
    flooded_building_ids: list[str] = []
    for b in gis_context.get("buildings", []):
        pt = Point(b["lon"], b["lat"])
        if flood_poly.contains(pt):
            flooded_building_ids.append(b["id"])

    road_nodes = gis_context.get("road_nodes", {})
    blocked_edges: list[tuple[str, str]] = []
    passable_edges: list[tuple[str, str]] = []
    for u, v in gis_context.get("road_edges", []):
        nu, nv = road_nodes[u], road_nodes[v]
        line = LineString([(nu["lon"], nu["lat"]), (nv["lon"], nv["lat"])])
        if flood_poly.intersects(line):
            blocked_edges.append((u, v))
        else:
            passable_edges.append((u, v))

    # Per-zone aggregation
    zone_stats: dict[str, dict[str, Any]] = {}
    for z in gis_context.get("zones", []):
        zid = z["zone_id"]
        # Approximate zone circle in degrees (~111320 m/deg)
        deg_rad = z["radius_m"] / 111320.0
        z_circle = Point(z["lon"], z["lat"]).buffer(deg_rad)
        inter_area = flood_poly.intersection(z_circle).area
        flood_frac = min(1.0, inter_area / max(1e-12, z_circle.area))

        z_people = 0
        z_vehicles = 0
        z_buildings = 0
        z_evidence: list[str] = []
        for d in detections:
            if haversine_m(z["lat"], z["lon"], d["lat"], d["lon"]) <= z["radius_m"] * 1.25:
                z_evidence.append(d["id"])
                cls = d["class"]
                if cls == "person":
                    z_people += 1
                elif cls in ("two_wheeler", "auto_rickshaw", "car", "bus", "truck", "boat"):
                    z_vehicles += 1
                elif cls == "building":
                    z_buildings += 1

        z_flooded_bldgs = sum(
            1
            for b in gis_context.get("buildings", [])
            if b["id"] in flooded_building_ids
            and haversine_m(z["lat"], z["lon"], b["lat"], b["lon"]) <= z["radius_m"] * 1.25
        )
        z_blocked_roads = sum(
            1
            for u, v in blocked_edges
            if min(
                haversine_m(z["lat"], z["lon"], road_nodes[u]["lat"], road_nodes[u]["lon"]),
                haversine_m(z["lat"], z["lon"], road_nodes[v]["lat"], road_nodes[v]["lon"]),
            )
            <= z["radius_m"] * 1.35
        )

        zone_stats[zid] = {
            "zone_id": zid,
            "zone_name": z["zone_name"],
            "lat": z["lat"],
            "lon": z["lon"],
            "flood_fraction": round(float(flood_frac), 3),
            "flooded_buildings": z_flooded_bldgs,
            "blocked_roads": z_blocked_roads,
            "people_detected": z_people,
            "vehicles_detected": z_vehicles,
            "buildings_detected": z_buildings,
            "critical_facilities_count": z["critical_facilities_count"],
            "population_exposed": z["population_exposed"],
            "evidence_ids": z_evidence[:12],
        }

    return {
        "flooded_building_ids": flooded_building_ids,
        "blocked_edges": blocked_edges,
        "passable_edges": passable_edges,
        "zone_stats": zone_stats,
    }


def route_avoiding_flood(
    gis_context: dict[str, Any],
    passable_edges: list[tuple[str, str]],
    target_lat: float,
    target_lon: float,
) -> dict[str, Any]:
    """Find shortest passable route from any hospital/shelter to the nearest node to target."""
    road_nodes = gis_context.get("road_nodes", {})
    graph = nx.Graph()
    for nid, coords in road_nodes.items():
        graph.add_node(nid, lat=coords["lat"], lon=coords["lon"])

    for u, v in passable_edges:
        dist = haversine_m(
            road_nodes[u]["lat"], road_nodes[u]["lon"], road_nodes[v]["lat"], road_nodes[v]["lon"]
        )
        graph.add_edge(u, v, weight=dist)

    # Nearest road node to target zone
    target_node = min(
        road_nodes.keys(),
        key=lambda nid: haversine_m(
            target_lat, target_lon, road_nodes[nid]["lat"], road_nodes[nid]["lon"]
        ),
    )

    best_fac = None
    best_dist = math.inf
    best_path: list[str] = []

    for fac in gis_context.get("facilities", []):
        src = fac["node_id"]
        if nx.has_path(graph, src, target_node):
            d = nx.shortest_path_length(graph, src, target_node, weight="weight")
            if d < best_dist:
                best_dist = float(d)
                best_fac = fac
                best_path = nx.shortest_path(graph, src, target_node, weight="weight")

    if best_fac is None:
        return {
            "accessibility_status": "isolated",
            "nearest_facility": gis_context["facilities"][0]["name"]
            if gis_context.get("facilities")
            else "Unknown",
            "route_distance_m": None,
            "route_coords": [],
        }

    coords = [[road_nodes[n]["lat"], road_nodes[n]["lon"]] for n in best_path]
    # If target_node is slightly away from zone center, check if last mile is accessible
    end_gap = haversine_m(
        target_lat, target_lon, road_nodes[target_node]["lat"], road_nodes[target_node]["lon"]
    )
    status = "accessible" if end_gap < 60.0 and len(best_path) >= 1 else "partially_blocked"
    return {
        "accessibility_status": status,
        "nearest_facility": best_fac["name"],
        "route_distance_m": round(best_dist + end_gap, 1),
        "route_coords": coords,
    }
