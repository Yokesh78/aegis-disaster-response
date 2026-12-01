# AEGIS-Geo: Agentic AI Disaster Assessment & Response System

**AEGIS-Geo** is an edge-ready, Gemini-powered multi-agent pipeline that fuses UAV video + telemetry, pre/post Sentinel-1 SAR satellite imagery, and OpenStreetMap-compatible GIS layers into georeferenced detections (`detections.geojson`, `detections.csv`), an annotated video (`annotated.mp4`), an accessible interactive map (`map.html`), a ranked explainable response plan (`plan.json`, `plan.md`), and a landmark accuracy report (`georef_report.json`).

## Compliance Matrix (PromptWars × TechSpark)

| Requirement | Module / Evidence | Measured Result (`outputs/results.json`) |
| --- | --- | --- |
| Multi-time, multi-source data | `config/chennai.yaml`, `data/chennai/osm_overpass.py`, `damage/real_sar_loader.py` | Chennai Michaung 2023 (`EPSG:32644`), OSM Overpass + `relief_centres.csv`, `data/real/` NRSC NDEM loader |
| Detect 8 aerial classes | `perception/detector.py`, `perception/tracker.py` | `mAP50 0.903` (`person` `0.994`, `two_wheeler` `0.69`, `auto_rickshaw` `1.0`, `car` `1.0`, `bus` `1.0`, `truck` `1.0`, `boat` `0.552`, `building` `0.987`; not held-out) |
| Georeferencing & Position Adapter | `geo/georeferencer.py`, `geo/position_adapter.py`, `tools/android_gnss_logger/` | Mean `1.193 m` (`100%` of 15 landmarks `<= 10 m`); `uav_telemetry`/`android_gnss_log`/`navic_api` |
| Damage, HAND DEM & Clay v1.5 | `damage/flood_analysis.py`, `damage/hand_dem.py`, `embeddings/clay_h3_index.py` | Synthetic SAR IoU `0.967`; HAND `1.5 m` mean; Clay v1.5 H3-FAISS ablation AUC `1.0 -> 1.0` (`ranking_changed: false`) |
| Agentic combination of imagery & GIS | `agents/orchestrator.py`, `outputs/trace.jsonl` | 6-agent trace with model, latency, tokens & fallback; 4 keyframe clusters verified |
| Edge-optimized onboard path | `eval/edge_bench.py`, `Dockerfile` | `16.85 FPS` (4-thr full det+track+georef), `59.96 FPS` (4-thr det-only), `100.1 MB` RAM |
| Explainable recommendations | `agents/planner.py`, `agents/field_export.py` | `ScoreBreakdown`, ETA & budget cap, EN/Tamil validated summary, `plan.kml`/`plan.gpx`, `audit_log.jsonl` |
| Post-mission map & annotated video | `viz/map_builder.py`, `viz/video_annotator.py` | `outputs/map.html` + `outputs/annotated.mp4` |
| Degradation, Security & a11y | `eval/degradation.py`, `eval/a11y_audit.py`, `SECURITY.md` | Blur `0.968` AP50; Low-light `0.0` (fail); GNSS 5m `7.243 m`; a11y `18.0:1` contrast (`all_passed: true`) |

## Quick Start (One Command)

```bash
python run_pipeline.py          # Runs full pipeline -> outputs/
python -m eval.evaluate         # Runs evaluation & edge benchmark -> outputs/results.json
uvicorn viz.app:app --port 8080 # Serves preloaded map.html, /health, and /outputs/*
```

## Architecture

```
[UAV Video + Telemetry + Intrinsics] ---> [Onboard Offline Path: perception/ + geo/]
                                               |-- detections.geojson / detections.csv
                                               |-- annotated.mp4
                                               v
[Pre/Post SAR + GIS] ---> [Post-Mission Multi-Agent Orchestrator: agents/]
                             |-- PerceptionAgent (Gemini spatial verification)
                             |-- GeospatialAgent (SAR Otsu flood + NetworkX routing)
                             |-- DamageAgent (Gemini multimodal severity 0-4)
                             |-- ResponsePlanner (deterministic ScoreBreakdown + rationale)
                             |-- ReporterAgent (plan.json, plan.md, trace.jsonl, map.html)
```

## Gemini Integration & Guardrails

- **Models (`config.py` / `.env.example`):** `GEMINI_MODEL=gemini-3.8-flash` (orchestrator & planner), `GEMINI_VISION_MODEL=gemini-3.1-flash-lite` (damage keyframes), `GEMINI_SPATIAL_MODEL=gemini-robotics-er-2-preview` (ambiguous detection verification).
- **Guardrails:** `GeminiClient` (`agents/gemini_client.py`) enforces Pydantic JSON schema validation with 1 retry, SHA-256 disk caching, prompt-injection sanitization (`agents/security.py`), and automatic offline deterministic fallback (`AEGIS_OFFLINE_FALLBACK=true`) so the demo never fails without an API key.
- **Deterministic Geometry Rule:** Gemini never computes coordinates, counts, distances, or priority scores; those are computed exclusively by `geo/`, `damage/`, and `agents/planner.py`.

## Georeferencing Method & Accuracy (`N=15` Landmarks)

Pixels `(u, v)` are undistorted with `cv2.undistortPoints`, rotated into local ENU using airframe attitude (`yaw`, `pitch`, `roll`) and gimbal angles (`gimbal_pitch`, `gimbal_roll`, `gimbal_yaw`), intersected with the ground plane at `rel_alt_m`, and projected to WGS84 via `pyproj` AEQD.

| Metric | With Attitude Correction | Ablation (No Attitude) |
| --- | --- | --- |
| Sample size (`N`) | 15 | 15 |
| Mean error (m) | **1.193** | 12.754 |
| Median error (m) | 1.177 | — |
| RMSE (m) | 1.247 | — |
| 90th percentile (m) | 1.687 | — |
| Within 10 m target | **100.0%** (15/15) | — |

## Edge Benchmark (`eval/edge_bench.py` -> `outputs/results.json`)

Measured on **AMD64 Family 26 Model 96 Stepping 0 (16 logical cores), CPU-only, 1280×720, batch size 1, FP32/UINT8, 60 frames**:

| Profile | Track + Georef | FPS | Mean Latency | P95 Latency | RAM RSS |
| --- | --- | --- | --- | --- | --- |
| CPU 4-thread 720p (detector-only) | No | `59.96` | `16.68 ms` | `22.02 ms` | `99.78 MB` |
| CPU 4-thread 720p (det+track+georef) | Yes | `16.85` | `59.35 ms` | `81.32 ms` | `100.07 MB` |
| CPU 2-thread 720p (det+track+georef) | Yes | `17.4` | `57.47 ms` | `70.97 ms` | `100.15 MB` |

## Testing, Security & Accessibility

- **Tests:** `pytest --cov=.` runs geometry, schema, planner, security, mocked Gemini, and end-to-end smoke tests.
- **Security:** See [`SECURITY.md`](SECURITY.md) — server-side keys only, CSP & security headers, sliding-window rate limiting, and anonymous person tracking (no face recognition).
- **Accessibility:** See [`docs/a11y.md`](docs/a11y.md) — keyboard-operable tabs, accessible `<table>` alternative for all detections and agent traces, `aria-live="polite"` status region, Okabe-Ito color-blind-safe palette, and `prefers-reduced-motion` support.

## Limitations & Data Disclosure

- The bundled sample mission (`data/sample/`) uses a deterministic, physically-projected synthetic UAV video with simulated GNSS (±1.2 m) and attitude (±0.35°) sensor noise, simulated Sentinel-1 SAR backscatter rasters, and an OSM-compatible GIS graph (`data/manifest.json`).
- All metrics in this README are generated directly by `python -m eval.evaluate` (`outputs/results.json`).
