"""Deterministic priority scoring, budget-capped resource allocation, and sensitivity analysis."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from config import AvailableResources, PriorityWeights
from schemas import ResponseRecommendation, ScoreBreakdown, ZoneDamageAssessment


def compute_zone_score(
    assessment: ZoneDamageAssessment,
    accessibility_status: str,
    weights: PriorityWeights,
) -> ScoreBreakdown:
    """Compute transparent 0–100 priority score from deterministic inputs."""
    people_norm = min(1.0, assessment.people_detected / 8.0)
    vuln_norm = min(
        1.0,
        0.5 * min(1.0, assessment.critical_facilities_count / 1.0)
        + 0.5 * min(1.0, assessment.population_exposed / 450.0),
    )
    flood_norm = min(1.0, 0.65 * assessment.flood_fraction + 0.35 * (assessment.severity / 4.0))
    inacc_map = {"accessible": 0.15, "partially_blocked": 0.60, "isolated": 1.0}
    inacc_norm = inacc_map.get(accessibility_status, 0.5)

    p_score = round(100.0 * weights.people_detected * people_norm, 2)
    v_score = round(100.0 * weights.vulnerability_facilities * vuln_norm, 2)
    f_score = round(100.0 * weights.flood_severity * flood_norm, 2)
    i_score = round(100.0 * weights.inaccessibility * inacc_norm, 2)
    h_score = round(100.0 * weights.hand_susceptibility * assessment.hand_susceptibility, 2)
    total = round(p_score + v_score + f_score + i_score + h_score, 2)

    return ScoreBreakdown(
        people_score=p_score,
        vulnerability_score=v_score,
        flood_score=f_score,
        inaccessibility_score=i_score,
        hand_score=h_score,
        total_score=total,
        weights={
            "people_detected": weights.people_detected,
            "vulnerability_facilities": weights.vulnerability_facilities,
            "flood_severity": weights.flood_severity,
            "inaccessibility": weights.inaccessibility,
            "hand_susceptibility": weights.hand_susceptibility,
        },
    )


def _allocate_zone_resources(
    assessment: ZoneDamageAssessment,
    accessibility: str,
    route_distance_m: float | None,
    remaining: dict[str, int],
    res_cfg: AvailableResources,
) -> tuple[dict[str, int], list[str], float, str]:
    """Allocate concrete resources within the remaining global pool and compute ETA."""
    alloc: dict[str, int] = {
        "rescue_boats": 0,
        "airlift_sorties": 0,
        "medical_units": 0,
        "road_crews": 0,
    }
    actions: list[str] = []
    dist_km = (route_distance_m if route_distance_m is not None else 1200.0) / 1000.0

    if accessibility == "isolated":
        if remaining["rescue_boats"] > 0:
            boats = min(2 if assessment.people_detected >= 3 else 1, remaining["rescue_boats"])
            alloc["rescue_boats"] = boats
            remaining["rescue_boats"] -= boats
            actions.append(f"Deploy {boats} swift-water rescue boat(s) for waterborne evacuation")
        if remaining["airlift_sorties"] > 0 and (assessment.severity >= 3 or alloc["rescue_boats"] == 0):
            alloc["airlift_sorties"] = 1
            remaining["airlift_sorties"] -= 1
            actions.append("Dispatch 1 helicopter airlift sortie for isolated casualty extraction")
        if alloc["airlift_sorties"] > 0:
            eta = res_cfg.dispatch_prep_min + (dist_km / res_cfg.airlift_speed_kmh) * 60.0
            eta_note = (
                f"{res_cfg.dispatch_prep_min:.0f}m prep + {dist_km:.2f} km airlift @ "
                f"{res_cfg.airlift_speed_kmh:.0f} km/h"
            )
        else:
            eta = res_cfg.dispatch_prep_min + (dist_km / res_cfg.boat_speed_kmh) * 60.0
            eta_note = (
                f"{res_cfg.dispatch_prep_min:.0f}m prep + {dist_km:.2f} km boat transit @ "
                f"{res_cfg.boat_speed_kmh:.0f} km/h"
            )
    else:
        if accessibility == "partially_blocked" and remaining["road_crews"] > 0:
            alloc["road_crews"] = 1
            remaining["road_crews"] -= 1
            actions.append("Deploy 1 road-clearance crew to reopen partially flooded corridor")
        if (assessment.critical_facilities_count > 0 or assessment.people_detected >= 2) and remaining["medical_units"] > 0:
            alloc["medical_units"] = 1
            remaining["medical_units"] -= 1
            actions.append("Dispatch 1 mobile medical & triage unit via passable route")
        if not actions and remaining["rescue_boats"] > 0 and assessment.flood_fraction >= 0.25:
            alloc["rescue_boats"] = 1
            remaining["rescue_boats"] -= 1
            actions.append("Stage 1 shallow-draft rescue boat for flood perimeter support")
        if not actions:
            actions.append("Assign reconnaissance & relief supply check (no heavy unit required)")
        eta = res_cfg.dispatch_prep_min + (dist_km / res_cfg.road_speed_kmh) * 60.0
        eta_note = (
            f"{res_cfg.dispatch_prep_min:.0f}m prep + {dist_km:.2f} km road transit @ "
            f"{res_cfg.road_speed_kmh:.0f} km/h"
        )

    return alloc, actions, round(eta, 1), eta_note


def rank_zones(
    assessments: list[ZoneDamageAssessment],
    routes_by_zone: dict[str, dict[str, Any]],
    weights: PriorityWeights,
    rationales: dict[str, str] | None = None,
    resources_cfg: AvailableResources | None = None,
) -> list[ResponseRecommendation]:
    """Rank zones by deterministic priority score with budget-capped resource allocation."""
    res_cfg = resources_cfg or AvailableResources()
    remaining = {
        "rescue_boats": res_cfg.rescue_boats,
        "airlift_sorties": res_cfg.airlift_sorties,
        "medical_units": res_cfg.medical_units,
        "road_crews": res_cfg.road_crews,
    }

    scored: list[tuple[float, ZoneDamageAssessment, ScoreBreakdown, dict[str, Any]]] = []
    for a in assessments:
        route = routes_by_zone[a.zone_id]
        acc = str(route["accessibility_status"])
        bd = compute_zone_score(a, acc, weights)
        scored.append((bd.total_score, a, bd, route))

    scored.sort(key=lambda item: item[0], reverse=True)

    recommendations: list[ResponseRecommendation] = []
    for idx, (score, a, bd, route) in enumerate(scored):
        acc = str(route["accessibility_status"])
        r_dist: float | None = route["route_distance_m"]
        alloc, actions, eta_min, eta_note = _allocate_zone_resources(
            a, acc, r_dist, remaining, res_cfg
        )
        ev_str = ", ".join(a.evidence_ids[:5]) if a.evidence_ids else "SAR_FLOOD_MASK"
        default_rationale = (
            f"{a.zone_name} ({a.zone_id}) scored {score:.1f}/100 with {a.people_detected} "
            f"detected people, {a.flood_fraction * 100:.0f}% flood coverage (severity {a.severity}/4), "
            f"and {acc.replace('_', ' ')} road access from {route['nearest_facility']} "
            f"(evidence: {ev_str})."
        )
        rationale = (rationales or {}).get(a.zone_id, default_rationale)

        why_next = None
        if idx + 1 < len(scored):
            next_score, next_a, _, _ = scored[idx + 1]
            diff = round(score - next_score, 2)
            why_next = (
                f"Ranked +{diff:.1f} pts above {next_a.zone_name} ({next_a.zone_id}) due to "
                f"higher combined people count ({a.people_detected} vs {next_a.people_detected}) "
                f"and flood impact ({a.flood_fraction * 100:.0f}% vs {next_a.flood_fraction * 100:.0f}%)."
            )

        recommendations.append(
            ResponseRecommendation(
                rank=idx + 1,
                zone_id=a.zone_id,
                zone_name=a.zone_name,
                priority_score=score,
                score_breakdown=bd,
                accessibility_status=acc,  # type: ignore[arg-type]
                nearest_facility=str(route["nearest_facility"]),
                route_distance_m=r_dist,
                route_coords=route["route_coords"],
                flooded_buildings=a.flooded_buildings,
                blocked_roads=a.blocked_roads,
                people_detected=a.people_detected,
                population_exposed=a.population_exposed,
                mean_hand_m=a.mean_hand_m,
                hand_susceptibility=a.hand_susceptibility,
                allocated_resources=alloc,
                eta_minutes=eta_min,
                eta_assumptions=eta_note,
                resource_deployment=actions,
                evidence_ids=a.evidence_ids,
                rationale=rationale,
                why_ranked_above_next=why_next,
            )
        )
    return recommendations


def compute_weight_sensitivity(
    assessments: list[ZoneDamageAssessment],
    routes_by_zone: dict[str, dict[str, Any]],
    base_weights: PriorityWeights,
    perturbation: float = 0.20,
) -> dict[str, Any]:
    """Perturb each weight by +/-20%, renormalize, and report whether zone ranking changes."""
    baseline = [
        r.zone_id for r in rank_zones(assessments, routes_by_zone, base_weights)
    ]
    weight_fields = (
        "people_detected",
        "vulnerability_facilities",
        "flood_severity",
        "inaccessibility",
        "hand_susceptibility",
    )
    scenarios: list[dict[str, Any]] = []
    flips = 0
    top_flips = 0

    for wf in weight_fields:
        for sign, label in ((1.0 + perturbation, "+20%"), (1.0 - perturbation, "-20%")):
            raw = {
                f: getattr(base_weights, f) * (sign if f == wf else 1.0)
                for f in weight_fields
            }
            total_w = sum(raw.values())
            norm_w = replace(
                base_weights,
                people_detected=raw["people_detected"] / total_w,
                vulnerability_facilities=raw["vulnerability_facilities"] / total_w,
                flood_severity=raw["flood_severity"] / total_w,
                inaccessibility=raw["inaccessibility"] / total_w,
            )
            order = [r.zone_id for r in rank_zones(assessments, routes_by_zone, norm_w)]
            changed = order != baseline
            top_changed = bool(order and baseline and order[0] != baseline[0])
            if changed:
                flips += 1
            if top_changed:
                top_flips += 1
            scenarios.append(
                {
                    "weight": wf,
                    "perturbation": label,
                    "ranking": order,
                    "ranking_changed": changed,
                    "top_zone_changed": top_changed,
                }
            )

    return {
        "perturbation_pct": int(perturbation * 100),
        "baseline_ranking": baseline,
        "ranking_changed_any": flips > 0,
        "top_zone_changed_any": top_flips > 0,
        "scenarios_tested": len(scenarios),
        "scenarios_with_rank_change": flips,
        "scenarios": scenarios,
    }
