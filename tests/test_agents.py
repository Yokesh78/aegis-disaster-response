"""Agent tests: mocked Gemini structured output, caching, offline fallback, and smoke test."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from pydantic import BaseModel

from agents.field_export import generate_field_summaries, validate_summary_numbers
from agents.gemini_client import GeminiClient
from config import GeminiConfig
from eval.a11y_audit import audit_map_html
from run_pipeline import run_end_to_end
from schemas import ResponsePlan
from viz.app import app


class _DummyReply(BaseModel):
    severity: int
    note: str


def test_gemini_offline_fallback_and_cache(tmp_path: Path) -> None:
    cfg = GeminiConfig(api_key="", offline_fallback=True, cache_dir=tmp_path / "cache")
    client = GeminiClient(cfg)
    fb = _DummyReply(severity=3, note="deterministic")
    res, src = client.generate_structured("Assess zone Z1", _DummyReply, fallback_obj=fb)
    assert src == "offline_fallback"
    assert res.severity == 3


def test_gemini_mocked_live_call_caches_result(tmp_path: Path) -> None:
    cfg = GeminiConfig(api_key="", offline_fallback=True, cache_dir=tmp_path / "cache")
    client = GeminiClient(cfg)
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.return_value = MagicMock(
        text='{"severity": 4, "note": "flooded"}'
    )
    client._client = mock_sdk

    res1, src1 = client.generate_structured("Assess zone Z1", _DummyReply)
    res2, src2 = client.generate_structured("Assess zone Z1", _DummyReply)
    assert src1 == "gemini_live"
    assert src2 == "gemini_cache"
    assert res1 == res2
    assert mock_sdk.models.generate_content.call_count == 1


def test_end_to_end_smoke() -> None:
    """Smoke test: runs full pipeline on sample mission and verifies all 6 deliverables."""
    res = run_end_to_end()
    assert res["detections_count"] > 0
    assert res["georef_mean_error_m"] <= 10.0
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    for fname in (
        "annotated.mp4",
        "detections.geojson",
        "detections.csv",
        "map.html",
        "plan.json",
        "plan.md",
        "plan.kml",
        "plan.gpx",
        "field_summary.json",
        "trace.jsonl",
        "georef_report.json",
    ):
        assert (out_dir / fname).exists(), f"Missing deliverable {fname}"

    plan = ResponsePlan.model_validate_json((out_dir / "plan.json").read_text(encoding="utf-8"))
    fs = generate_field_summaries(plan)
    assert fs["numbers_validated"] is True
    ok_bad, unknown = validate_summary_numbers("Fake 99999 people", plan)
    assert ok_bad is False
    assert "99999" in unknown
    a11y = audit_map_html(out_dir / "map.html")
    assert a11y["all_passed"] is True


def test_audit_endpoint() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/audit",
        json={"zone_id": "Z1", "rank": 1, "decision": "approved", "reason": "Confirmed by UAV"},
    )
    assert resp.status_code == 200
    assert resp.json()["entry"]["decision"] == "approved"
    g = client.get("/api/audit")
    assert g.status_code == 200
    assert len(g.json()["entries"]) >= 1
