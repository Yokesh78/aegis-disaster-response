"""FastAPI web service for AEGIS-Geo with security headers, rate limiting, and /health."""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import UTC
from functools import lru_cache
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from config import get_config

app = FastAPI(title="AEGIS-Geo Disaster Assessment Service", version="0.1.0")

_RATE_WINDOW_S = 60.0
_RATE_MAX_REQ = 600
_ip_hits: dict[str, list[float]] = defaultdict(list)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next: Any) -> Response:
    """Apply sliding-window rate limiting and strict security headers."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    hits = [t for t in _ip_hits[client_ip] if now - t < _RATE_WINDOW_S]
    if len(hits) >= _RATE_MAX_REQ:
        return JSONResponse({"detail": "Rate limit exceeded. Try again shortly."}, status_code=429)
    hits.append(now)
    _ip_hits[client_ip] = hits

    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self' https://unpkg.com https://*.tile.openstreetmap.org https://server.arcgisonline.com; "
        "script-src 'self' 'unsafe-inline' https://unpkg.com; "
        "style-src 'self' 'unsafe-inline' https://unpkg.com; "
        "img-src 'self' data: https://*.tile.openstreetmap.org https://server.arcgisonline.com https://unpkg.com;"
    )
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    cfg = get_config()
    return {
        "status": "ok",
        "commit_hash": cfg.commit_hash,
        "model": cfg.gemini.orchestrator_model,
        "offline_fallback": cfg.gemini.offline_fallback,
        "gemini_live_configured": bool(cfg.gemini.api_key),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> Response:
    cfg = get_config()
    map_file = cfg.outputs_dir / "map.html"
    if not map_file.exists():
        raise HTTPException(status_code=404, detail="map.html not generated yet. Run make demo.")
    return HTMLResponse(map_file.read_text(encoding="utf-8"))


@app.get("/outputs/{filename}")
def get_output_file(filename: str) -> FileResponse:
    cfg = get_config()
    allowed = {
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
        "audit_log.jsonl",
        "results.json",
        "georef_mc_sweep.png",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="File not found")
    target = (cfg.outputs_dir / filename).resolve()
    if not target.exists() or not target.is_relative_to(cfg.outputs_dir.resolve()):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)


@app.get("/api/results")
def get_results() -> JSONResponse:
    cfg = get_config()
    res_file = cfg.outputs_dir / "results.json"
    if not res_file.exists():
        raise HTTPException(status_code=404, detail="results.json not found. Run make eval.")
    import json

    return JSONResponse(json.loads(res_file.read_text(encoding="utf-8")))


@lru_cache(maxsize=120)
def _read_annotated_frame_jpeg(video_path_str: str, frame_idx: int) -> bytes | None:
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return bytes(buf) if ok_enc else None


@app.get("/api/frame/{frame_idx}")
def get_annotated_frame(frame_idx: int) -> Response:
    if frame_idx < 0 or frame_idx > 500:
        raise HTTPException(status_code=400, detail="Frame index out of range")
    cfg = get_config()
    video_path = cfg.outputs_dir / "annotated.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="annotated.mp4 not found")
    jpeg_bytes = _read_annotated_frame_jpeg(str(video_path), frame_idx)
    if jpeg_bytes is None:
        raise HTTPException(status_code=404, detail="Frame not available")
    return Response(content=jpeg_bytes, media_type="image/jpeg")


@app.get("/api/sar/{kind}")
def get_sar_image(kind: str) -> FileResponse:
    if kind not in ("pre", "post"):
        raise HTTPException(status_code=404, detail="Invalid SAR image kind")
    cfg = get_config()
    target = cfg.data_dir / "sample" / f"sat_{kind}.png"
    if not target.exists():
        raise HTTPException(status_code=404, detail="SAR image not found")
    return FileResponse(target, media_type="image/png")


@app.post("/api/audit")
def post_audit(entry: dict[str, Any]) -> dict[str, Any]:
    import json
    from datetime import datetime

    decision = str(entry.get("decision", "")).lower()
    if decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="decision must be 'approved' or 'rejected'")
    zone_id = str(entry.get("zone_id", "")).strip()
    reason = str(entry.get("reason", "")).strip()
    if not zone_id or not reason:
        raise HTTPException(status_code=400, detail="zone_id and reason are required")

    cfg = get_config()
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "zone_id": zone_id,
        "rank": int(entry.get("rank", 0)),
        "decision": decision,
        "reason": reason[:300],
        "reviewer": str(entry.get("reviewer", "operator"))[:80],
    }
    audit_path = cfg.outputs_dir / "audit_log.jsonl"
    with audit_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return {"status": "ok", "entry": record}


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    import json

    cfg = get_config()
    audit_path = cfg.outputs_dir / "audit_log.jsonl"
    if not audit_path.exists():
        return {"entries": []}
    entries = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"entries": entries}


@app.post("/api/run-sample")
def run_sample_endpoint() -> dict[str, Any]:
    from run_pipeline import run_end_to_end

    _read_annotated_frame_jpeg.cache_clear()
    res = run_end_to_end()
    return {
        "status": "ok",
        "detections_count": res["detections_count"],
        "georef_mean_error_m": res["georef_mean_error_m"],
        "top_zone": res["top_zone"],
    }
