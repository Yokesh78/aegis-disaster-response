# Prompt Engineering & Iteration Log (`PROMPTS.md`)

> In-product system prompts live separately in [`prompts/`](prompts/). This file records the key prompts used to design, build, and verify AEGIS-Geo, including iterations and verification checks.

## 1. Georeferencing Pinhole + Attitude Spec
- **Purpose:** Implement deterministic pixel-to-WGS84 projection using camera intrinsics, distortion, airframe attitude, and gimbal angles.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Implement `geo/georeferencer.py` with Brown-Conrady undistortion, a right-handed camera-to-ENU rotation matrix combining gimbal pitch/roll/yaw and airframe pitch/roll/yaw, ground-plane ray intersection, and `pyproj` AEQD-to-WGS84 transformation. Include an ablation flag `use_attitude=False`."*
- **Iteration & Verification:** Initial draft inverted gimbal pitch sign; corrected so `gimbal_pitch=-90` maps optical axis `+Z_cam` to `-Z_enu` (Down) and image-up `-Y_cam` to North. Verified with synthetic nadir tests (`tests/test_georef.py::test_synthetic_nadir_center_pixel`, `test_synthetic_nadir_known_ground_offset`).

## 2. Onboard Tiled Detection & ByteTrack Aggregation
- **Purpose:** Detect people, vehicles, and buildings offline on edge CPU without duplicate track counts.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Build `perception/detector.py` and `perception/tracker.py` with keyframe-only tiled inference, two-stage ByteTrack IoU association (high-confidence >=0.50 then low-confidence >=0.25), and per-track best-frame aggregation into one `DetectionRecord`."*
- **Iteration & Verification:** Added class-aware NMS across tile boundaries (`iou_thresh=0.4`) after initial tiling produced duplicate boundary boxes. Verified via `eval/evaluate.py` mAP50 proxy and `tests/test_agents.py::test_end_to_end_smoke`.

## 3. DamageAgent Multimodal Schema & Rubric
- **Purpose:** Obtain structured 0–4 flood severity assessments from Gemini without allowing fabricated coordinates or counts.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Define `prompts/damage_agent.md` and `agents/orchestrator.py` so `DamageAgent` receives pre/post satellite PNGs and deterministic GIS stats, outputs strict `ZoneDamageAssessment` JSON, and overwrites numeric counts from deterministic GIS outputs."*
- **Iteration & Verification:** Version 1 trusted all returned JSON fields; Version 2 pins `flood_fraction`, `flooded_buildings`, `blocked_roads`, `people_detected`, and `evidence_ids` to deterministic GIS values post-parse. Verified with mocked Gemini + offline fallback tests in `tests/test_agents.py`.

## 4. Deterministic Priority Scoring & Explainability
- **Purpose:** Rank disaster zones transparently with auditable score breakdowns and comparative explanations.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Implement `agents/planner.py` using configurable `PriorityWeights` (people, vulnerability, flood severity, inaccessibility) to produce `ScoreBreakdown` and `why_ranked_above_next` comparisons, leaving Gemini to write only the 2-sentence responder rationale."*
- **Iteration & Verification:** Added `why_ranked_above_next` delta explanation after reviewing responder clarity. Verified in `tests/test_planner.py::test_priority_ranking_prefers_high_people_and_flood`.

## 5. Prompt Injection & Web Security Hardening
- **Purpose:** Prevent untrusted telemetry captions from hijacking Gemini prompts and harden FastAPI endpoints.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Create `agents/security.py:sanitize_prompt_text()` to strip control characters and neutralize instruction-override phrases, and add CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and sliding-window rate limiting to `viz/app.py`."*
- **Iteration & Verification:** Added `tests/test_security.py` covering injection redaction and HTTP security headers on `/health`.

## 6. Accessible Map & Table UI
- **Purpose:** Ensure `map.html` is keyboard-operable, color-blind-safe, and provides a full table alternative.
- **Tool / Model:** Antigravity / Gemini 4 Hydrogen (Medium)
- **Prompt:** *"Build `viz/map_builder.py` with Leaflet layers, Okabe-Ito color-blind-safe markers, keyboard-accessible tabs for Map / Detections Table / Response Plan / Agent Trace, an `aria-live="polite"` status region, and `prefers-reduced-motion` CSS."*
- **Iteration & Verification:** Documented in `docs/a11y.md` and verified HTML structure and tab/table generation in end-to-end run.
