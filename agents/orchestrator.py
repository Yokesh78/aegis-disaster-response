"""Six-agent mission orchestrator with tool-call trace logging, spatial verification, and exports."""

from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from agents.field_export import export_plan_gpx, export_plan_kml, generate_field_summaries
from agents.gemini_client import GeminiClient
from agents.planner import compute_weight_sensitivity, rank_zones
from config import RuntimeConfig
from damage.flood_analysis import (
    extract_sar_flood_polygon,
    intersect_flood_with_gis,
    route_avoiding_flood,
)
from damage.hand_dem import evaluate_zone_hand
from data.chennai.osm_overpass import load_chennai_config
from embeddings.clay_h3_index import run_clay_h3_analysis
from perception.detector import _iou
from schemas import (
    DetectionRecord,
    DetectionsGeoJSON,
    GeoJSONFeature,
    ResponsePlan,
    ResponseRecommendation,
    ToolTraceEvent,
    ZoneDamageAssessment,
)


class _SpatialBox(BaseModel):
    id: str
    box_2d: list[int] = Field(
        ..., min_length=4, max_length=4, description="[ymin, xmin, ymax, xmax] in 0..1000"
    )


class _ClusterVerificationReply(BaseModel):
    boxes: list[_SpatialBox]


class _RationaleReply(BaseModel):
    rationale: str


class MissionOrchestrator:
    """Coordinates PerceptionAgent, GeospatialAgent, DamageAgent, ResponsePlanner, ReporterAgent."""

    def __init__(self, cfg: RuntimeConfig) -> None:
        self.cfg = cfg
        self.gemini = GeminiClient(cfg.gemini)
        self.trace_events: list[ToolTraceEvent] = []

    def _log_trace(
        self,
        agent: str,
        tool: str,
        model_name: str,
        inputs_summary: dict[str, Any],
        outputs_summary: dict[str, Any],
        duration_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        offline_fallback: bool = True,
        status: str = "ok",
    ) -> None:
        """Append a structured tool-call event to the in-memory trace log."""
        self.trace_events.append(
            ToolTraceEvent(
                timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                agent=agent,
                tool=tool,
                model_name=model_name,
                inputs_summary=inputs_summary,
                outputs_summary=outputs_summary,
                duration_ms=round(duration_ms, 2),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                offline_fallback=offline_fallback,
                status=status,  # type: ignore[arg-type]
            )
        )

    def _verify_keyframe_clusters(
        self,
        records: list[DetectionRecord],
        output_dir: Path,
        video_path: Path | None,
        frame_width: int,
        frame_height: int,
    ) -> dict[str, Any]:
        """Batch low-confidence detections by keyframe cluster and verify via Gemini."""
        t0 = time.perf_counter()
        low_conf = [r for r in records if r.confidence <= 0.85]
        clusters: dict[int, list[DetectionRecord]] = {}
        for rec in low_conf:
            clusters.setdefault((rec.frame // 10) * 10, []).append(rec)

        verified_count, checked_count = 0, 0
        in_tok, out_tok, used_fallback = 0, 0, True
        cache_dir = self.cfg.gemini.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video_path)) if (video_path and video_path.exists()) else None

        for ckey, crecs in list(clusters.items())[:4]:
            kf_img_path = self._extract_keyframe(cap, ckey, cache_dir)
            fallback_cluster = self._build_cluster_fallback(crecs, frame_width, frame_height)
            summary_reqs = [
                {"id": r.id, "class": r.class_name, "conf": r.confidence} for r in crecs
            ]
            reply, src = self.gemini.generate_structured(
                prompt=(
                    f"Verify detections in keyframe cluster {ckey}: {json.dumps(summary_reqs)}. "
                    "Return JSON with normalized 0-1000 [ymin, xmin, ymax, xmax] box_2d per id."
                ),
                schema=_ClusterVerificationReply,
                model_name=self.cfg.gemini.spatial_model,
                image_paths=kf_img_path,
                fallback_obj=fallback_cluster,
            )
            in_tok += self.gemini.last_input_tokens
            out_tok += self.gemini.last_output_tokens
            if src != "offline_fallback":
                used_fallback = False

            box_by_id = {b.id: b.box_2d for b in reply.boxes}
            for r in crecs:
                checked_count += 1
                nb = box_by_id.get(r.id)
                if nb is None:
                    r.verified_by_gemini = False
                    continue
                px_box = (
                    nb[1] * frame_width / 1000.0,
                    nb[0] * frame_height / 1000.0,
                    nb[3] * frame_width / 1000.0,
                    nb[2] * frame_height / 1000.0,
                )
                agreed = (
                    _iou((r.bbox_px[0], r.bbox_px[1], r.bbox_px[2], r.bbox_px[3]), px_box) >= 0.35
                )
                r.verified_by_gemini = agreed
                if agreed:
                    verified_count += 1

        if cap is not None:
            cap.release()
        if checked_count > 0:
            self._rewrite_detection_exports(records, output_dir)

        agreement_rate = round(verified_count / max(1, checked_count), 3) if checked_count else None
        summary = {
            "clusters_queried": min(4, len(clusters)),
            "records_checked": checked_count,
            "agreed": verified_count,
            "agreement_rate": agreement_rate,
        }
        self._log_trace(
            agent="PerceptionAgent",
            tool="verify_keyframe_clusters",
            model_name=self.cfg.gemini.spatial_model,
            inputs_summary={"total_records": len(records), "clusters": min(4, len(clusters))},
            outputs_summary=summary,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=in_tok,
            output_tokens=out_tok,
            offline_fallback=used_fallback,
            status="fallback" if used_fallback else "ok",
        )
        return summary

    @staticmethod
    def _extract_keyframe(
        cap: cv2.VideoCapture | None, frame_idx: int, cache_dir: Path
    ) -> list[Path]:
        if cap is None:
            return []
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok_f, frame_bgr = cap.read()
        if not ok_f:
            return []
        tmp_kf = cache_dir / f"kf_{frame_idx}.jpg"
        cv2.imwrite(str(tmp_kf), frame_bgr)
        return [tmp_kf]

    @staticmethod
    def _build_cluster_fallback(
        crecs: list[DetectionRecord], frame_width: int, frame_height: int
    ) -> _ClusterVerificationReply:
        fb_boxes = [
            _SpatialBox(
                id=r.id,
                box_2d=[
                    int(round(1000.0 * r.bbox_px[1] / frame_height)),
                    int(round(1000.0 * r.bbox_px[0] / frame_width)),
                    int(round(1000.0 * r.bbox_px[3] / frame_height)),
                    int(round(1000.0 * r.bbox_px[2] / frame_width)),
                ],
            )
            for r in crecs
        ]
        return _ClusterVerificationReply(boxes=fb_boxes)

    @staticmethod
    def _rewrite_detection_exports(records: list[DetectionRecord], output_dir: Path) -> None:
        fc = DetectionsGeoJSON(
            features=[
                GeoJSONFeature(
                    geometry={"type": "Point", "coordinates": [r.lon, r.lat]},
                    properties=r.model_dump(by_alias=True),
                )
                for r in records
            ]
        )
        (output_dir / "detections.geojson").write_text(
            fc.model_dump_json(indent=2), encoding="utf-8"
        )
        fieldnames = [
            "id",
            "track_id",
            "class",
            "confidence",
            "bbox_px",
            "lat",
            "lon",
            "frame",
            "timestamp_utc",
            "source",
            "verified_by_gemini",
        ]
        with (output_dir / "detections.csv").open("w", newline="", encoding="utf-8") as fh:
            cw = csv.DictWriter(fh, fieldnames=fieldnames)
            cw.writeheader()
            for r in records:
                row = r.model_dump(by_alias=True)
                row["bbox_px"] = json.dumps(row["bbox_px"])
                cw.writerow(row)

    def _run_geospatial_stage(
        self,
        records: list[DetectionRecord],
        pre_sar_path: Path,
        post_sar_path: Path,
        gis_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract SAR flood extent, GIS impact, flood-avoiding routes, HAND DEM, and Clay embeddings."""
        t0 = time.perf_counter()
        pre_sar = np.load(pre_sar_path)
        post_sar = np.load(post_sar_path)
        flood_poly, flood_mask = extract_sar_flood_polygon(
            pre_sar, post_sar, gis_context["sar_bounds"]
        )
        det_dicts = [r.model_dump(by_alias=True) for r in records]
        impact = intersect_flood_with_gis(flood_poly, gis_context, det_dicts)

        routes_by_zone = {
            z["zone_id"]: route_avoiding_flood(
                gis_context, impact["passable_edges"], z["lat"], z["lon"]
            )
            for z in gis_context.get("zones", [])
        }
        hand_res = evaluate_zone_hand(
            gis_context.get("zones", []),
            gis_context["sar_bounds"],
            real_dem_path=self.cfg.data_dir / "real" / "dem.npy",
        )
        chennai_cfg = (
            load_chennai_config(self.cfg.chennai_config_path)
            if self.cfg.chennai_config_path.exists()
            else {"wards": []}
        )
        clay_res = run_clay_h3_analysis(
            self.cfg.clay,
            gis_context.get("zones", []),
            impact["zone_stats"],
            hand_res["per_zone"],
            chennai_cfg.get("wards", []),
            real_s2_pre=self.cfg.data_dir / "real" / "s2_pre.npy",
            real_s2_post=self.cfg.data_dir / "real" / "s2_post.npy",
        )
        self._log_trace(
            agent="GeospatialAgent",
            tool="sar_flood_hand_clay_routing",
            model_name=self.cfg.clay.model_name,
            inputs_summary={
                "zones": len(gis_context.get("zones", [])),
                "roads": len(gis_context.get("road_edges", [])),
                "dem_source": hand_res["dem_source"],
            },
            outputs_summary={
                "flooded_buildings": len(impact["flooded_building_ids"]),
                "blocked_roads": len(impact["blocked_edges"]),
                "clay_sar_auc": clay_res["embedding_change_vs_sar_auc"],
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            offline_fallback=False,
            status="ok",
        )
        return {
            "flood_polygon": flood_poly,
            "flood_mask": flood_mask,
            "impact": impact,
            "routes_by_zone": routes_by_zone,
            "hand_dem": hand_res,
            "embedding_analysis": clay_res,
        }

    def _assess_zone_damage(
        self,
        impact: dict[str, Any],
        hand_res: dict[str, Any],
        sat_pre_img: Path,
        sat_post_img: Path,
    ) -> list[ZoneDamageAssessment]:
        """Run multimodal DamageAgent per zone while pinning deterministic GIS counts."""
        t0 = time.perf_counter()
        assessments: list[ZoneDamageAssessment] = []
        any_live, in_tok, out_tok = False, 0, 0

        for zid, st in impact["zone_stats"].items():
            ff = st["flood_fraction"]
            sev = (
                4 if ff >= 0.65 else 3 if ff >= 0.40 else 2 if ff >= 0.15 else 1 if ff > 0.02 else 0
            )
            z_hand = hand_res["per_zone"].get(zid, {})
            fallback_assess = ZoneDamageAssessment(
                zone_id=zid,
                zone_name=st["zone_name"],
                severity=sev,
                flood_fraction=ff,
                flooded_buildings=st["flooded_buildings"],
                blocked_roads=st["blocked_roads"],
                people_detected=st["people_detected"],
                vehicles_detected=st["vehicles_detected"],
                critical_facilities_count=st["critical_facilities_count"],
                population_exposed=st["population_exposed"],
                mean_hand_m=z_hand.get("mean_hand_m"),
                hand_susceptibility=float(z_hand.get("hand_susceptibility", 0.0)),
                evidence_ids=st["evidence_ids"],
                visual_cues=[
                    f"SAR backscatter drop over {ff * 100:.0f}% of zone",
                    f"{st['flooded_buildings']} inundated structures, {st['blocked_roads']} blocked road links",
                ],
                assessed_by="deterministic_fallback",
            )
            assess, src = self.gemini.generate_structured(
                prompt=(
                    f"Assess flood damage for {st['zone_name']} ({zid}). "
                    f"Deterministic GIS stats: flood_fraction={ff}, flooded_buildings={st['flooded_buildings']}, "
                    f"blocked_roads={st['blocked_roads']}, people_detected={st['people_detected']}, "
                    f"evidence_ids={st['evidence_ids']}. Return ZoneDamageAssessment JSON."
                ),
                schema=ZoneDamageAssessment,
                model_name=self.cfg.gemini.vision_model,
                image_paths=[sat_pre_img, sat_post_img],
                fallback_obj=fallback_assess,
            )
            in_tok += self.gemini.last_input_tokens
            out_tok += self.gemini.last_output_tokens
            if src == "gemini_live":
                any_live = True
            assess.assessed_by = src
            assess.flood_fraction = ff
            assess.flooded_buildings = st["flooded_buildings"]
            assess.blocked_roads = st["blocked_roads"]
            assess.people_detected = st["people_detected"]
            assess.vehicles_detected = st["vehicles_detected"]
            assess.mean_hand_m = z_hand.get("mean_hand_m")
            assess.hand_susceptibility = float(z_hand.get("hand_susceptibility", 0.0))
            assess.evidence_ids = st["evidence_ids"]
            assessments.append(assess)

        self._log_trace(
            agent="DamageAgent",
            tool="assess_zone_damage",
            model_name=self.cfg.gemini.vision_model,
            inputs_summary={"zones_assessed": len(assessments)},
            outputs_summary={"max_severity": max((a.severity for a in assessments), default=0)},
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=in_tok,
            output_tokens=out_tok,
            offline_fallback=not any_live,
            status="ok" if any_live else "fallback",
        )
        return assessments

    def _plan_and_explain(
        self,
        assessments: list[ZoneDamageAssessment],
        routes_by_zone: dict[str, dict[str, Any]],
        records: list[DetectionRecord],
    ) -> tuple[list[ResponseRecommendation], dict[str, Any]]:
        """Compute deterministic priority ranking, responder rationales, and weight sensitivity."""
        t0 = time.perf_counter()
        prelim_recs = rank_zones(
            assessments, routes_by_zone, self.cfg.weights, resources_cfg=self.cfg.resources
        )
        rationales: dict[str, str] = {}
        in_tok, out_tok, plan_live = 0, 0, False

        for prec in prelim_recs:
            fb = _RationaleReply(rationale=prec.rationale)
            rep, r_src = self.gemini.generate_structured(
                prompt=(
                    f"Write a concise 2-sentence emergency responder rationale for {prec.zone_name} "
                    f"(Rank #{prec.rank}, score {prec.priority_score}/100, access={prec.accessibility_status}, "
                    f"nearest_facility={prec.nearest_facility}, evidence={prec.evidence_ids[:5]})."
                ),
                schema=_RationaleReply,
                model_name=self.cfg.gemini.orchestrator_model,
                fallback_obj=fb,
            )
            in_tok += self.gemini.last_input_tokens
            out_tok += self.gemini.last_output_tokens
            if r_src == "gemini_live":
                plan_live = True
            rationales[prec.zone_id] = rep.rationale

        final_recs = rank_zones(
            assessments,
            routes_by_zone,
            self.cfg.weights,
            rationales=rationales,
            resources_cfg=self.cfg.resources,
        )
        rec_by_id = {r.id: r for r in records}
        for frec in final_recs:
            has_low_conf = any(
                (rec_by_id[eid].confidence < 0.70 or rec_by_id[eid].verified_by_gemini is False)
                for eid in frec.evidence_ids
                if eid in rec_by_id
            )
            frec.needs_human_review = bool(not self.gemini.is_live or has_low_conf)

        sensitivity = compute_weight_sensitivity(assessments, routes_by_zone, self.cfg.weights)
        self._log_trace(
            agent="ResponsePlanner",
            tool="rank_and_explain_zones",
            model_name=self.cfg.gemini.orchestrator_model,
            inputs_summary={"zones": len(assessments)},
            outputs_summary={"top_zone": final_recs[0].zone_id if final_recs else None},
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            input_tokens=in_tok,
            output_tokens=out_tok,
            offline_fallback=not plan_live,
            status="ok" if plan_live else "fallback",
        )
        return final_recs, sensitivity

    def _write_reporter_outputs(
        self,
        records: list[DetectionRecord],
        final_recs: list[ResponseRecommendation],
        impact: dict[str, Any],
        gis_context: dict[str, Any],
        output_dir: Path,
    ) -> tuple[ResponsePlan, dict[str, Any]]:
        """Assemble plan.json, plan.md, field_summary.json, KML/GPX, and trace.jsonl."""
        t0 = time.perf_counter()
        vehicle_classes = ("two_wheeler", "auto_rickshaw", "car", "bus", "truck", "boat")
        plan = ResponsePlan(
            mission_id=str(gis_context.get("mission_id", "MISSION_SAMPLE")),
            generated_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            model_used=self.cfg.gemini.orchestrator_model,
            offline_fallback_used=not self.gemini.is_live,
            summary=(
                f"Assessed {len(final_recs)} zones across {len(records)} tracked UAV detections. "
                f"Top priority: {final_recs[0].zone_name} ({final_recs[0].priority_score:.1f}/100)."
                if final_recs
                else "No zones assessed."
            ),
            total_people_detected=sum(1 for r in records if r.class_name == "person"),
            total_vehicles_detected=sum(1 for r in records if r.class_name in vehicle_classes),
            total_buildings_detected=sum(1 for r in records if r.class_name == "building"),
            flooded_buildings_total=len(impact["flooded_building_ids"]),
            blocked_road_segments_total=len(impact["blocked_edges"]),
            recommendations=final_recs,
        )
        (output_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "plan.md").write_text(self._render_plan_md(plan), encoding="utf-8")
        field_summary = generate_field_summaries(plan, output_dir / "field_summary.json")
        export_plan_kml(plan, gis_context.get("zones", []), output_dir / "plan.kml")
        export_plan_gpx(plan, gis_context.get("zones", []), output_dir / "plan.gpx")

        self._log_trace(
            agent="ReporterAgent",
            tool="write_plan_and_exports",
            model_name="deterministic-reporter",
            inputs_summary={"recommendations": len(final_recs)},
            outputs_summary={
                "plan_json": "outputs/plan.json",
                "kml": "outputs/plan.kml",
                "gpx": "outputs/plan.gpx",
                "summary_validated": field_summary["numbers_validated"],
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            offline_fallback=False,
            status="ok",
        )
        with (output_dir / "trace.jsonl").open("w", encoding="utf-8") as fh:
            for ev in self.trace_events:
                fh.write(ev.model_dump_json() + "\n")
        return plan, field_summary

    def run_post_mission(
        self,
        records: list[DetectionRecord],
        pre_sar_path: Path,
        post_sar_path: Path,
        sat_pre_img: Path,
        sat_post_img: Path,
        gis_context: dict[str, Any],
        output_dir: Path,
        video_path: Path | None = None,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> dict[str, Any]:
        """Execute post-mission agent pipeline and write all deliverables."""
        output_dir.mkdir(parents=True, exist_ok=True)
        self.trace_events = []

        gemini_verif = self._verify_keyframe_clusters(
            records, output_dir, video_path, frame_width, frame_height
        )
        geo_out = self._run_geospatial_stage(records, pre_sar_path, post_sar_path, gis_context)
        assessments = self._assess_zone_damage(
            geo_out["impact"], geo_out["hand_dem"], sat_pre_img, sat_post_img
        )
        final_recs, sensitivity = self._plan_and_explain(
            assessments, geo_out["routes_by_zone"], records
        )
        plan, field_summary = self._write_reporter_outputs(
            records, final_recs, geo_out["impact"], gis_context, output_dir
        )

        return {
            "plan": plan,
            "flood_polygon": geo_out["flood_polygon"],
            "flood_mask": geo_out["flood_mask"],
            "impact": geo_out["impact"],
            "sensitivity": sensitivity,
            "hand_dem": geo_out["hand_dem"],
            "embedding_analysis": geo_out["embedding_analysis"],
            "gemini_verification": gemini_verif,
            "field_summary": field_summary,
            "gemini_stats": self.gemini.stats(),
        }

    @staticmethod
    def _render_plan_md(plan: ResponsePlan) -> str:
        lines = [
            f"# Disaster Response Plan — {plan.mission_id}",
            "",
            f"- **Generated:** {plan.generated_utc}",
            f"- **Model:** `{plan.model_used}` (Offline fallback: `{plan.offline_fallback_used}`)",
            f"- **Summary:** {plan.summary}",
            f"- **Detections:** {plan.total_people_detected} people, {plan.total_vehicles_detected} vehicles, {plan.total_buildings_detected} buildings",
            f"- **Flood Impact:** {plan.flooded_buildings_total} flooded buildings, {plan.blocked_road_segments_total} blocked road segments",
            "",
            "## Ranked Priority Recommendations",
            "",
        ]
        for rec in plan.recommendations:
            bd = rec.score_breakdown
            lines.extend(
                [
                    f"### Rank #{rec.rank}: {rec.zone_name} (`{rec.zone_id}`) — Score {rec.priority_score:.1f}/100"
                    + (" [Needs Human Review]" if rec.needs_human_review else ""),
                    f"- **Accessibility:** `{rec.accessibility_status}` | **Nearest Facility:** {rec.nearest_facility}"
                    + (f" ({rec.route_distance_m:.0f} m)" if rec.route_distance_m else ""),
                    f"- **Score Breakdown:** People `{bd.people_score}`, Vulnerability `{bd.vulnerability_score}`, Flood `{bd.flood_score}`, Inaccessibility `{bd.inaccessibility_score}`, HAND `{bd.hand_score}`",
                    f"- **Evidence IDs:** {', '.join(rec.evidence_ids) if rec.evidence_ids else 'SAR_FLOOD_MASK'}",
                    f"- **ETA:** {rec.eta_minutes} min ({rec.eta_assumptions})",
                    f"- **Resources:** {', '.join(rec.resource_deployment)}",
                    f"- **Rationale:** {rec.rationale}",
                ]
            )
            if rec.why_ranked_above_next:
                lines.append(f"- **Comparative Ranking:** {rec.why_ranked_above_next}")
            lines.append("")
        return "\n".join(lines)
