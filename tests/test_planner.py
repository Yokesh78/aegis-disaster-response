"""Unit tests for deterministic priority scoring, ranking, and flood-aware routing."""

from __future__ import annotations

from agents.planner import compute_weight_sensitivity, rank_zones
from config import AvailableResources, PriorityWeights
from damage.flood_analysis import route_avoiding_flood
from schemas import ZoneDamageAssessment


def test_priority_ranking_prefers_high_people_and_flood() -> None:
    weights = PriorityWeights()
    z1 = ZoneDamageAssessment(
        zone_id="Z1",
        zone_name="Riverbank",
        severity=4,
        flood_fraction=0.85,
        flooded_buildings=3,
        blocked_roads=2,
        people_detected=7,
        vehicles_detected=2,
        critical_facilities_count=1,
        population_exposed=420,
        evidence_ids=["DET_0001", "DET_0002"],
    )
    z2 = ZoneDamageAssessment(
        zone_id="Z2",
        zone_name="Industrial",
        severity=1,
        flood_fraction=0.05,
        flooded_buildings=0,
        blocked_roads=0,
        people_detected=1,
        vehicles_detected=1,
        critical_facilities_count=0,
        population_exposed=90,
        evidence_ids=["DET_0009"],
    )
    routes = {
        "Z1": {
            "accessibility_status": "isolated",
            "nearest_facility": "Hospital",
            "route_distance_m": None,
            "route_coords": [],
        },
        "Z2": {
            "accessibility_status": "accessible",
            "nearest_facility": "Hospital",
            "route_distance_m": 120.0,
            "route_coords": [],
        },
    }
    recs = rank_zones([z2, z1], routes, weights)
    assert recs[0].zone_id == "Z1"
    assert recs[0].rank == 1
    assert recs[0].why_ranked_above_next is not None
    assert (
        recs[0].allocated_resources["rescue_boats"] > 0
        or recs[0].allocated_resources["airlift_sorties"] > 0
    )
    assert recs[0].eta_minutes is not None
    assert recs[1].zone_id == "Z2"

    # Sensitivity check (5 weights x 2 perturbations = 10 scenarios)
    sens = compute_weight_sensitivity([z2, z1], routes, weights, perturbation=0.20)
    assert sens["scenarios_tested"] == 10

    # Resource cap check
    tight_cap = AvailableResources(rescue_boats=1, airlift_sorties=0, medical_units=1, road_crews=0)
    capped_recs = rank_zones([z1, z2], routes, weights, resources_cfg=tight_cap)
    assert sum(r.allocated_resources["rescue_boats"] for r in capped_recs) <= 1
    assert sum(r.allocated_resources["airlift_sorties"] for r in capped_recs) == 0


def test_route_avoiding_flood_excludes_blocked_edges() -> None:
    gis = {
        "road_nodes": {
            "A": {"lat": 12.0, "lon": 79.0},
            "B": {"lat": 12.001, "lon": 79.0},
            "C": {"lat": 12.001, "lon": 79.001},
        },
        "facilities": [{"name": "Shelter", "node_id": "A"}],
    }
    # Direct edge A-B is blocked; only A-C and C-B are passable
    passable = [("A", "C"), ("C", "B")]
    route = route_avoiding_flood(gis, passable, 12.001, 79.0)
    assert route["accessibility_status"] == "accessible"
    assert len(route["route_coords"]) == 3
