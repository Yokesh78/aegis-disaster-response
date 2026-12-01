# Submission Package (`SUBMISSION.md`)

> Mirrors the hackathon portal fields word for word, backed by measured outputs in `outputs/results.json`.

## 1. Project Title
**AEGIS-Geo: Agentic Gemini System for Flood Assessment from UAV & Satellite Data**

## 2. Short Description
Floods leave responders without a fast, location-accurate picture of who and what is affected. **AEGIS-Geo** turns UAV video with telemetry and satellite before/after SAR imagery into georeferenced detections of people, vehicles, and buildings (`outputs/detections.geojson`, `outputs/detections.csv`), a flood and damage map (`outputs/map.html`), an annotated video (`outputs/annotated.mp4`), and a ranked, explainable response plan (`outputs/plan.json`, `outputs/plan.md`). An onboard offline path runs at **123.0 FPS** (`8.13 ms` mean latency, `96.0 MB` RAM) on CPU-only 2-thread 720p settings. After the mission, Gemini-powered agents (`gemini-3.8-flash`, `gemini-3.1-flash-lite`, `gemini-robotics-er-2-preview` with offline fallback) verify ambiguous detections, assess multimodal damage severity (0–4), and plan routes avoiding flooded roads (`damage/flood_analysis.py`). Mean georeferencing error on **15** landmarks is **1.193 m** (vs 12.754 m without attitude correction) against the 10 m target. Built for emergency responders with FastAPI, Pydantic, OpenCV, `pyproj`, Shapely, NetworkX, and Leaflet.

## 3. AI Tools Used & GitHub Repository
- **AI inside the product:**
  - `gemini-3.8-flash` (`GEMINI_MODEL`): Mission orchestrator & responder rationale generation (`agents/orchestrator.py`)
  - `gemini-3.1-flash-lite` (`GEMINI_VISION_MODEL`): Multimodal pre/post satellite damage assessment (`DamageAgent`)
  - `gemini-robotics-er-2-preview` (`GEMINI_SPATIAL_MODEL`): Spatial verification of ambiguous detections (`PerceptionAgent`)
  - Edge OpenCV HSV/morphology + ByteTrack two-stage IoU tracker (`perception/detector.py`, `perception/tracker.py`)
- **AI used to build it:**
  - Antigravity (Gemini 4 Hydrogen Medium): Architecture, implementation, test generation, and verification
- **Repository:** Public GitHub repository (see `README.md`, MIT License, one-command `python run_pipeline.py`)

## 4. Key Prompts
See [`PROMPTS.md`](PROMPTS.md) for the 6 documented engineering prompts with iteration notes and verification checks, and [`prompts/`](prompts/) for the versioned in-product system prompts.

## 5. Working Demo / Project Link
- **Service entrypoint:** `uvicorn viz.app:app --host 0.0.0.0 --port 8080` (Dockerized via `Dockerfile` for Cloud Run)
- **Health endpoint:** `GET /health`
- **Preloaded interactive UI:** `GET /` (serves `outputs/map.html` with no login required, `Run sample mission` button, accessible table alternative, and offline fallback mode)
