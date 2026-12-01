"""Generates Deliverable 4: interactive, accessible Emergency Operations Command map.html."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, mapping

from schemas import DetectionRecord, ResponsePlan, ToolTraceEvent, UAVTelemetry


def build_map_html(
    output_path: Path,
    records: list[DetectionRecord],
    flood_poly: Polygon,
    gis_context: dict[str, Any],
    impact: dict[str, Any],
    telemetries: list[UAVTelemetry],
    plan: ResponsePlan,
    trace_events: list[ToolTraceEvent],
) -> Path:
    """Build an interactive, keyboard-accessible Emergency Operations Command map.html."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_file = output_path.parent / "results.json"
    eval_results: dict[str, Any] | None = None
    if results_file.exists():
        try:
            eval_results = json.loads(results_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            eval_results = None

    summary_file = output_path.parent / "field_summary.json"
    field_summary: dict[str, Any] | None = None
    if summary_file.exists():
        try:
            field_summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            field_summary = None

    payload = {
        "origin": gis_context["origin"],
        "detections": [r.model_dump(by_alias=True) for r in records],
        "flood_geojson": mapping(flood_poly) if not flood_poly.is_empty else None,
        "uav_path": [[t.lat, t.lon] for t in telemetries[::2]],
        "uav_frames": [
            {
                "frame": t.frame,
                "lat": t.lat,
                "lon": t.lon,
                "alt": t.rel_alt_m,
                "ts": t.timestamp_utc,
            }
            for t in telemetries
        ],
        "zones": gis_context.get("zones", []),
        "road_nodes": gis_context["road_nodes"],
        "blocked_edges": impact["blocked_edges"],
        "passable_edges": impact["passable_edges"],
        "facilities": gis_context["facilities"],
        "plan": plan.model_dump(),
        "trace": [ev.model_dump() for ev in trace_events],
        "eval_results": eval_results,
        "field_summary": field_summary,
    }

    html = _HTML_TEMPLATE.replace("__AEGIS_DATA_JSON__", json.dumps(payload))
    output_path.write_text(html, encoding="utf-8")
    return output_path


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AEGIS-Geo — Disaster Assessment &amp; Response Command</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" crossorigin="" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" crossorigin="" />
  <style>
    :root {
      --chrome: #0b1120;
      --chrome-2: #111827;
      --chrome-border: #1e293b;
      --bg: #f1f5f9;
      --surface: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      /* Okabe-Ito color-blind-safe palette */
      --person: #d55e00;
      --vehicle: #e69f00;
      --building: #0072b2;
      --blocked: #cc79a7;
      --safe: #009e73;
      --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }
    .skip-link {
      position: absolute;
      left: -9999px;
      top: 0;
      background: var(--chrome);
      color: #fff;
      padding: 8px 14px;
      z-index: 9999;
    }
    .skip-link:focus { left: 8px; top: 8px; }
    header {
      background: var(--chrome);
      color: #f8fafc;
      padding: 12px 20px;
      border-bottom: 1px solid var(--chrome-border);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; flex-direction: column; gap: 2px; }
    .brand-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    header h1 {
      margin: 0;
      font-size: 1.15rem;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }
    .status-badge {
      font-size: 0.72rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      background: #1e293b;
      color: #38bdf8;
      border: 1px solid #334155;
    }
    .subtitle { font-size: 0.82rem; color: #cbd5e1; margin: 0; }
    .nav-tabs { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    button {
      font: inherit;
      font-size: 0.85rem;
      cursor: pointer;
      border-radius: 6px;
      border: 1px solid var(--border);
      padding: 7px 12px;
      background: var(--surface);
      color: var(--ink);
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out), transform 120ms ease-out;
    }
    button:active { transform: scale(0.97); }
    button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {
      outline: 3px solid #38bdf8;
      outline-offset: 2px;
    }
    .tab-btn {
      background: var(--chrome-2);
      color: #e2e8f0;
      border-color: #334155;
    }
    .tab-btn[aria-selected="true"] {
      background: var(--building);
      color: #ffffff;
      border-color: #38bdf8;
      font-weight: 600;
    }
    .btn-primary {
      background: var(--safe);
      color: #ffffff;
      border-color: var(--safe);
      font-weight: 600;
    }
    .btn-sm { padding: 4px 9px; font-size: 0.78rem; }

    /* Telemetry & Winning-Protocol KPI Strip */
    .kpi-strip {
      background: var(--chrome-2);
      color: #f8fafc;
      padding: 10px 20px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px;
      border-bottom: 1px solid var(--chrome-border);
    }
    .kpi-item {
      border-left: 3px solid #334155;
      padding-left: 10px;
    }
    .kpi-item.kpi-pass { border-left-color: var(--safe); }
    .kpi-item.kpi-info { border-left-color: #38bdf8; }
    .kpi-item.kpi-warn { border-left-color: var(--person); }
    .kpi-label { font-size: 0.72rem; color: #94a3b8; display: block; }
    .kpi-val { font-size: 1.05rem; font-weight: 700; letter-spacing: -0.01em; }
    .kpi-sub { font-size: 0.74rem; color: #cbd5e1; display: block; }

    .sr-live {
      background: #e2e8f0;
      color: var(--ink);
      padding: 6px 20px;
      font-size: 0.82rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }
    .export-links a {
      color: var(--building);
      font-weight: 600;
      text-decoration: none;
      margin-left: 10px;
      font-size: 0.8rem;
    }
    .export-links a:hover { text-decoration: underline; }

    main { padding: 14px 20px; max-width: 1520px; margin: 0 auto; }
    .panel { display: none; }
    .panel.active { display: block; }

    .command-grid {
      display: grid;
      grid-template-columns: 1fr 410px;
      gap: 14px;
      align-items: start;
    }
    @media (max-width: 1080px) {
      .command-grid { grid-template-columns: 1fr; }
    }
    #map {
      height: 680px;
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--border);
    }
    .dock {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      max-height: 680px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .dock-section {
      border-top: 1px solid var(--border);
      padding-top: 12px;
    }
    .dock-section:first-child { border-top: none; padding-top: 0; }
    .dock h2 {
      font-size: 0.92rem;
      margin: 0 0 8px;
      letter-spacing: -0.01em;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    /* UAV Replay & SAR Compare */
    .replay-frame {
      width: 100%;
      aspect-ratio: 16 / 9;
      background: var(--chrome);
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .replay-frame img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .replay-controls {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 8px;
    }
    .replay-controls input[type="range"] { flex: 1; }
    .sar-box {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .sar-compare {
      position: relative;
      width: 100%;
      height: 150px;
      border-radius: 6px;
      overflow: hidden;
      border: 1px solid var(--border);
      background: var(--chrome);
    }
    .sar-compare img {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }

    /* Layer Toggles */
    .layer-toggles {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      font-size: 0.8rem;
    }
    .layer-toggle {
      display: flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
    }
    .swatch {
      width: 12px;
      height: 12px;
      border-radius: 3px;
      display: inline-block;
      flex-shrink: 0;
    }

    /* Priority Zone Interactive List */
    .zone-btn {
      width: 100%;
      text-align: left;
      padding: 10px;
      margin-bottom: 8px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #f8fafc;
    }
    .zone-btn:hover { background: #eef2ff; border-color: var(--building); }
    .zone-btn.selected { border-color: var(--building); background: #eff6ff; }
    .zone-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-weight: 700;
      font-size: 0.86rem;
    }
    .access-pill {
      font-size: 0.7rem;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 600;
    }
    .acc-isolated { background: #fee2e2; color: #991b1b; }
    .acc-partially_blocked { background: #fef3c7; color: #92400e; }
    .acc-accessible { background: #d1fae5; color: #065f46; }
    .score-bar {
      display: flex;
      height: 7px;
      border-radius: 4px;
      overflow: hidden;
      margin: 6px 0;
      background: #e2e8f0;
    }
    .zone-meta { font-size: 0.78rem; color: var(--muted); margin: 0; max-width: 72ch; }

    /* Table & Filters */
    .table-toolbar {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
      margin-bottom: 10px;
    }
    .table-toolbar input, .table-toolbar select {
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      font-size: 0.85rem;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      font-size: 0.85rem;
      border: 1px solid var(--border);
    }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }
    th { background: #f1f5f9; font-weight: 600; }
    tbody tr.clickable-row { cursor: pointer; }
    tbody tr.clickable-row:hover { background: #eff6ff; }

    .plan-entry {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 12px;
    }
    .plan-entry p { margin: 5px 0; max-width: 76ch; font-size: 0.88rem; }
    .ev-chip {
      display: inline-block;
      font-family: ui-monospace, SFMono-Regular, monospace;
      font-size: 0.75rem;
      background: #f1f5f9;
      border: 1px solid var(--border);
      padding: 1px 6px;
      border-radius: 4px;
      margin: 2px 4px 2px 0;
    }
    .synthetic-banner {
      background: #fef3c7;
      color: #78350f;
      border-bottom: 1px solid #f59e0b;
      padding: 6px 20px;
      font-size: 0.82rem;
      font-weight: 600;
      display: none;
    }
    .synthetic-banner.visible { display: block; }
    .badge-type {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 0.74rem;
      font-weight: 600;
    }
    .type-synthetic, .type-simulated { background: #fef3c7; color: #92400e; }
    .type-real { background: #d1fae5; color: #065f46; }
    .method-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 16px;
    }
    .method-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
    }
    .method-card h3 { margin: 0 0 10px; font-size: 1rem; }
    .mc-plot { max-width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; margin-bottom: 12px; }
    .cls-icon {
      display: flex;
      align-items: center;
      justify-content: center;
      color: #ffffff;
      font-weight: 700;
      font-size: 11px;
      border: 2px solid #ffffff;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
    }
    .cls-person { background: #d55e00; border-radius: 50%; }
    .cls-two_wheeler { background: #0891b2; border-radius: 50%; }
    .cls-auto_rickshaw { background: #eab308; border-radius: 4px; color: #0f172a; }
    .cls-car { background: #e69f00; border-radius: 4px; color: #0f172a; }
    .cls-bus { background: #9333ea; border-radius: 3px; }
    .cls-truck { background: #16a34a; border-radius: 3px; }
    .cls-boat { background: #0f172a; border-radius: 999px; border-color: #38bdf8; }
    .cls-building { background: #7c3aed; border-radius: 3px; }
    .weight-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.74rem;
      color: var(--muted);
      margin-bottom: 8px;
    }
    .weight-legend span { display: inline-flex; align-items: center; gap: 4px; }
    .evidence-drawer {
      position: fixed;
      top: 0;
      right: 0;
      width: min(440px, 100vw);
      height: 100vh;
      background: var(--surface);
      border-left: 1px solid var(--border);
      z-index: 2000;
      padding: 18px;
      overflow-y: auto;
      transform: translateX(100%);
      opacity: 0;
      pointer-events: none;
      transition: transform 240ms var(--ease-out), opacity 180ms var(--ease-out);
    }
    .evidence-drawer.open {
      transform: translateX(0);
      opacity: 1;
      pointer-events: auto;
    }
    .drawer-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
      margin-bottom: 12px;
    }
    .drawer-head h2 { margin: 0; font-size: 1.05rem; }
    .drawer-section { margin-bottom: 14px; }
    .drawer-section h3 { margin: 0 0 6px; font-size: 0.88rem; color: var(--muted); }
    .drawer-section p { margin: 4px 0; font-size: 0.86rem; max-width: 72ch; }
    @media (prefers-reduced-motion: reduce) {
      .evidence-drawer { transition: opacity 150ms linear; transform: none; }
      .evidence-drawer:not(.open) { display: none; }
      button { transition: background-color 140ms linear; }
      button:active { transform: none; }
    }
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header>
    <div class="brand">
      <div class="brand-row">
        <h1>AEGIS-Geo Operations Command</h1>
        <span class="status-badge" id="mode-badge">Checking mode...</span>
      </div>
      <p class="subtitle" id="mission-subtitle">Loading mission...</p>
    </div>
    <nav class="nav-tabs" role="tablist" aria-label="Mission views">
      <button class="tab-btn" role="tab" aria-selected="true" aria-controls="panel-map" id="tab-map">Command Map</button>
      <button class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-table" id="tab-table">Detections Table</button>
      <button class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-plan" id="tab-plan">Response Plan</button>
      <button class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-trace" id="tab-trace">Agent Trace</button>
      <button class="tab-btn" role="tab" aria-selected="false" aria-controls="panel-data" id="tab-data">Data &amp; Method</button>
      <button class="btn-primary" id="btn-run-sample" type="button">Run sample mission</button>
    </nav>
  </header>

  <div class="synthetic-banner" id="synthetic-banner" role="note">
    SYNTHETIC / SIMULATED SCENARIO: Metrics below are computed on generated UAV video, simulated GNSS/IMU telemetry, and simulated SAR rasters unless a real tile is supplied in data/real/.
  </div>

  <section class="kpi-strip" aria-label="Measured pipeline telemetry">
    <div class="kpi-item kpi-pass">
      <span class="kpi-label">Georeferencing Error</span>
      <span class="kpi-val" id="kpi-georef">--</span>
      <span class="kpi-sub" id="kpi-georef-sub">Loading from results.json...</span>
    </div>
    <div class="kpi-item kpi-info">
      <span class="kpi-label">Onboard Edge Throughput</span>
      <span class="kpi-val" id="kpi-edge">--</span>
      <span class="kpi-sub" id="kpi-edge-sub">Loading from results.json...</span>
    </div>
    <div class="kpi-item kpi-warn">
      <span class="kpi-label">Detection &amp; Tracking</span>
      <span class="kpi-val" id="kpi-dets">--</span>
      <span class="kpi-sub" id="kpi-dets-sub">Loading from results.json...</span>
    </div>
    <div class="kpi-item kpi-info">
      <span class="kpi-label">SAR Flood Extent IoU</span>
      <span class="kpi-val" id="kpi-sar">--</span>
      <span class="kpi-sub" id="kpi-sar-sub">Loading from results.json...</span>
    </div>
    <div class="kpi-item kpi-pass">
      <span class="kpi-label">Top Priority Zone</span>
      <span class="kpi-val" id="kpi-top">--</span>
      <span class="kpi-sub" id="kpi-top-sub">Loading from results.json...</span>
    </div>
  </section>

  <div class="sr-live" role="status" aria-live="polite" id="status-region">
    <span>Sample mission preloaded. Click a priority zone or detection row to focus the map.</span>
    <span class="export-links">
      Deliverables:
      <a href="/outputs/detections.geojson" target="_blank" rel="noopener">detections.geojson</a>
      <a href="/outputs/detections.csv" target="_blank" rel="noopener">detections.csv</a>
      <a href="/outputs/annotated.mp4" target="_blank" rel="noopener">annotated.mp4</a>
      <a href="/outputs/plan.json" target="_blank" rel="noopener">plan.json</a>
      <a href="/outputs/plan.md" target="_blank" rel="noopener">plan.md</a>
      <a href="/outputs/plan.kml" target="_blank" rel="noopener">plan.kml</a>
      <a href="/outputs/plan.gpx" target="_blank" rel="noopener">plan.gpx</a>
    </span>
  </div>

  <main id="main-content">
    <section id="panel-map" class="panel active" role="tabpanel" aria-labelledby="tab-map">
      <div class="command-grid">
        <div id="map" tabindex="0" aria-label="Interactive disaster assessment map"></div>
        <aside class="dock" aria-label="UAV replay, SAR compare, layers, and priority zones">
          <div class="dock-section">
            <h2>
              <span>Onboard UAV Replay (Synced)</span>
              <span id="frame-label" style="font-size:0.75rem;color:var(--muted);">Frame 0</span>
            </h2>
            <div class="replay-frame">
              <img id="replay-img" src="/api/frame/0" alt="Annotated UAV video frame" />
            </div>
            <div class="replay-controls">
              <button type="button" class="btn-sm" id="btn-play">Play</button>
              <input type="range" id="frame-slider" min="0" max="89" value="0" aria-label="UAV frame scrubber" />
            </div>
          </div>

          <div class="dock-section sar-box">
            <h2>
              <span>Sentinel-1 SAR Pre / Post</span>
              <span id="sar-label" style="font-size:0.75rem;color:var(--muted);">Post-flood 100%</span>
            </h2>
            <div class="sar-compare">
              <img src="/api/sar/pre" alt="Pre-disaster Sentinel-1 SAR" />
              <img id="sar-post-img" src="/api/sar/post" alt="Post-disaster Sentinel-1 SAR" style="opacity:1;" />
            </div>
            <input type="range" id="sar-slider" min="0" max="100" value="100" aria-label="Pre to post SAR blend slider" />
          </div>

          <div class="dock-section">
            <h2>
              <span>Map Layers &amp; Class Key</span>
              <button type="button" class="btn-sm" id="btn-zoom-fit">Zoom to fit</button>
            </h2>
            <div class="layer-toggles" id="layer-toggles"></div>
          </div>

          <div class="dock-section">
            <h2>Ranked Priority Zones</h2>
            <div class="weight-legend" id="weight-legend"></div>
            <div id="sidebar-zones"></div>
          </div>
        </aside>
      </div>
    </section>

    <section id="panel-table" class="panel" role="tabpanel" aria-labelledby="tab-table">
      <h2>Georeferenced Detections (Click any row to locate on map)</h2>
      <div class="table-toolbar">
        <label>Class:
          <select id="filter-class">
            <option value="all">All 8 classes</option>
            <option value="person">Person</option>
            <option value="two_wheeler">Two-Wheeler</option>
            <option value="auto_rickshaw">Auto-Rickshaw</option>
            <option value="car">Car</option>
            <option value="bus">Bus</option>
            <option value="truck">Truck</option>
            <option value="boat">Boat</option>
            <option value="building">Building</option>
          </select>
        </label>
        <label>Search ID:
          <input type="search" id="filter-search" placeholder="e.g. DET_0005" />
        </label>
        <span id="table-count" style="font-size:0.85rem;color:var(--muted);"></span>
      </div>
      <div style="overflow-x:auto;margin-bottom:18px;">
        <table>
          <thead>
            <tr>
              <th>ID</th><th>Class</th><th>Track</th><th>Confidence</th>
              <th>Latitude</th><th>Longitude</th><th>Frame</th><th>Timestamp (UTC)</th>
            </tr>
          </thead>
          <tbody id="detections-tbody"></tbody>
        </table>
      </div>
      <h2>Priority Zones Summary Table</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Rank</th><th>Zone</th><th>Score</th><th>Access</th><th>People</th><th>Flooded Bldgs</th><th>Blocked Roads</th><th>ETA (min)</th></tr>
          </thead>
          <tbody id="zones-tbody"></tbody>
        </table>
      </div>
    </section>

    <section id="panel-plan" class="panel" role="tabpanel" aria-labelledby="tab-plan">
      <h2>Explainable Response Plan &amp; Field Summaries (EN / தமிழ்)</h2>
      <div class="method-card" id="field-summary-box" style="margin-bottom:14px;"></div>
      <div id="plan-container"></div>
      <div class="method-card" style="margin-top:14px;">
        <h3>Operator Decision Audit Log (outputs/audit_log.jsonl)</h3>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Timestamp</th><th>Zone</th><th>Rank</th><th>Decision</th><th>Reason</th><th>Reviewer</th></tr></thead>
            <tbody id="audit-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="panel-trace" class="panel" role="tabpanel" aria-labelledby="tab-trace">
      <h2>Multi-Agent Tool-Call Trace (trace.jsonl)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Timestamp</th><th>Agent</th><th>Tool</th><th>Model</th><th>Latency</th><th>Tokens (In/Out)</th><th>Offline Fallback</th><th>Inputs</th><th>Outputs</th><th>Status</th></tr>
          </thead>
          <tbody id="trace-tbody"></tbody>
        </table>
      </div>
    </section>

    <section id="panel-data" class="panel" role="tabpanel" aria-labelledby="tab-data">
      <h2>Data Provenance, Evaluation Methodology &amp; Benchmarks</h2>
      <div class="method-grid">
        <div class="method-card">
          <h3>1. Input Data Provenance &amp; Known Limits</h3>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Input</th><th>Source</th><th>Type</th><th>Licence</th><th>Known Limits</th></tr></thead>
              <tbody id="provenance-tbody"></tbody>
            </table>
          </div>
          <p id="real-sar-note" style="margin:10px 0 0;font-size:0.86rem;"></p>
        </div>

        <div class="method-card">
          <h3>2. Georeferencing Monte Carlo Noise Sweep &amp; Per-Landmark Errors</h3>
          <p id="georef-prov-note" style="font-size:0.86rem;margin:0 0 10px;"></p>
          <img class="mc-plot" src="/outputs/georef_mc_sweep.png" alt="Georeferencing Monte Carlo noise sweep chart" />
          <div style="overflow-x:auto;margin-bottom:14px;">
            <table>
              <thead><tr><th>Regime</th><th>Trials</th><th>GNSS &sigma;</th><th>Alt &sigma;</th><th>Att &sigma;</th><th>Sync &Delta;t</th><th>Mean</th><th>Median</th><th>RMSE</th><th>P90</th><th>&le;10 m</th></tr></thead>
              <tbody id="mc-tbody"></tbody>
            </table>
          </div>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Landmark</th><th>Frame</th><th>True Lat/Lon</th><th>Est Lat/Lon</th><th>Error (m)</th><th>No-Attitude Ablation (m)</th></tr></thead>
              <tbody id="landmark-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="method-card">
          <h3>3. Detection &amp; Tracking Evaluation</h3>
          <p id="det-split-note" style="font-size:0.86rem;margin:0 0 10px;"></p>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>AP50</th></tr></thead>
              <tbody id="det-metrics-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="method-card">
          <h3>4. Constrained Edge Benchmarks</h3>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Profile</th><th>Hardware</th><th>Res</th><th>Model / Precision</th><th>Batch</th><th>Track+Georef</th><th>FPS</th><th>Mean (ms)</th><th>P95 (ms)</th><th>RAM (MB)</th></tr></thead>
              <tbody id="bench-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="method-card">
          <h3>5. Degradation &amp; Robustness Tests</h3>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Scenario</th><th>Measured Outcome</th><th>Status</th></tr></thead>
              <tbody id="degradation-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="method-card">
          <h3>6. Clay v1.5 H3-FAISS Embeddings, HAND &amp; Held-Out Ward Ablation</h3>
          <p id="clay-summary" style="font-size:0.86rem;margin:0 0 10px;"></p>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Zone</th><th>H3 Cell (Res 9)</th><th>Look-Alike Prior</th><th>Cluster</th><th>Score</th></tr></thead>
              <tbody id="clay-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  </main>

  <aside class="evidence-drawer" id="evidence-drawer" aria-label="Zone evidence drawer" aria-hidden="true">
    <div class="drawer-head">
      <h2 id="drawer-title">Zone Evidence</h2>
      <button type="button" class="btn-sm" id="drawer-close">Close</button>
    </div>
    <div id="drawer-body"></div>
  </aside>

  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js" crossorigin=""></script>
  <script>
    const DATA = __AEGIS_DATA_JSON__;
    const statusText = document.querySelector("#status-region > span");
    document.getElementById("mission-subtitle").textContent =
      DATA.plan.mission_id + " — " + DATA.plan.summary;

    const modeBadge = document.getElementById("mode-badge");
    modeBadge.textContent = DATA.plan.offline_fallback_used
      ? "OFFLINE FALLBACK (" + DATA.plan.model_used + ")"
      : "GEMINI LIVE (" + DATA.plan.model_used + ")";

    // Populate KPI strip & Data/Method tab strictly from results.json
    if (DATA.eval_results) {
      const er = DATA.eval_results;
      if (er.is_synthetic_scenario) {
        document.getElementById("synthetic-banner").classList.add("visible");
      }
      const g = er.georeferencing;
      document.getElementById("kpi-georef").textContent = g.mean_error_m + " m mean (N=" + g.sample_size + ")";
      document.getElementById("kpi-georef-sub").textContent =
        g.within_10m_pct + "% of landmarks within 10 m · Ablation: " + g.ablation_no_attitude_mean_m + " m";

      const fullBench = (er.edge_benchmarks || []).find((b) => b.includes_tracking_and_georef) || (er.edge_benchmarks || [])[0];
      if (fullBench) {
        document.getElementById("kpi-edge").textContent = fullBench.fps + " FPS (" + fullBench.threads + "-thr full)";
        document.getElementById("kpi-edge-sub").textContent =
          fullBench.mean_latency_ms + " ms · " + fullBench.ram_rss_mb + " MB · " + fullBench.hardware;
      }

      const det = er.detection;
      document.getElementById("kpi-dets").textContent =
        "mAP50 " + det.mAP50 + " · " + DATA.detections.length + " tracks";
      document.getElementById("kpi-dets-sub").textContent =
        "ID switches: " + det.tracking.id_switches + " · Dup rate: " + det.tracking.duplicate_rate +
        (det.evaluated_on_held_out ? "" : " · Not held-out");

      const realSar = er.real_sar_eval || {};
      document.getElementById("kpi-sar").textContent =
        er.synthetic_flood_sar_iou + " IoU (synthetic)";
      document.getElementById("kpi-sar-sub").textContent = realSar.available
        ? "Real Sen1Floods11 IoU: " + realSar.real_flood_iou
        : "Real SAR tile: placeholder (data/real/)";

      // Provenance Table
      const provTbody = document.getElementById("provenance-tbody");
      (er.data_provenance || []).forEach((row) => {
        const tr = document.createElement("tr");
        const cls = row.data_type.includes("real") ? "type-real" : "type-synthetic";
        tr.innerHTML = `<td><strong>${row.input}</strong></td><td><code>${row.source}</code></td><td><span class="badge-type ${cls}">${row.data_type}</span></td><td>${row.licence}</td><td>${row.known_limits}</td>`;
        provTbody.appendChild(tr);
      });
      document.getElementById("real-sar-note").textContent =
        "Real Sentinel-1 / Sen1Floods11 status: " + (realSar.note || "Not evaluated");

      // Georef Provenance, Monte Carlo Table & Landmark Table
      document.getElementById("georef-prov-note").textContent =
        (g.provenance_note || "") + " (Same simulator: " + g.same_simulator_provenance + ")";
      const mcTbody = document.getElementById("mc-tbody");
      ((g.monte_carlo || {}).regimes || []).forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${r.regime}</strong></td><td>${r.trials}</td><td>${r.gnss_sigma_m} m</td><td>${r.alt_sigma_m} m</td><td>${r.att_sigma_deg}&deg;</td><td>${r.time_offset_s} s</td><td>${r.mean_m} m</td><td>${r.median_m} m</td><td>${r.rmse_m} m</td><td>${r.p90_m} m</td><td>${r.within_10m_pct}%</td>`;
        mcTbody.appendChild(tr);
      });
      const lmTbody = document.getElementById("landmark-tbody");
      (g.per_landmark_errors_m || []).forEach((lm) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${lm.landmark_id} (${lm.name})</td><td>${lm.frame}</td><td>${lm.true_lat}, ${lm.true_lon}</td><td>${lm.est_lat}, ${lm.est_lon}</td><td><strong>${lm.error_m}</strong></td><td>${lm.no_attitude_error_m}</td>`;
        lmTbody.appendChild(tr);
      });

      // Detection Table
      document.getElementById("det-split-note").textContent =
        "Dataset: " + det.dataset + " | Held-out split: " + det.evaluated_on_held_out +
        " | Tracking: " + det.tracking.unique_tracks + " tracks, " + det.tracking.id_switches +
        " ID switches, duplicate rate " + det.tracking.duplicate_rate;
      const detMetTbody = document.getElementById("det-metrics-tbody");
      Object.entries(det.per_class || {}).forEach(([clsName, m]) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${clsName}</strong></td><td>${m.precision}</td><td>${m.recall}</td><td>${m.ap50}</td>`;
        detMetTbody.appendChild(tr);
      });

      // Edge Benchmark Table
      const benchTbody = document.getElementById("bench-tbody");
      (er.edge_benchmarks || []).forEach((b) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${b.profile}</strong></td><td>${b.hardware}</td><td>${b.resolution}</td><td>${b.model} (${b.precision})</td><td>${b.batch_size}</td><td>${b.includes_tracking_and_georef}</td><td><strong>${b.fps}</strong></td><td>${b.mean_latency_ms}</td><td>${b.p95_latency_ms}</td><td>${b.ram_rss_mb}</td>`;
        benchTbody.appendChild(tr);
      });

      // Degradation Tests Table
      const degTbody = document.getElementById("degradation-tbody");
      (er.degradation_tests || []).forEach((d) => {
        const tr = document.createElement("tr");
        const details = Object.entries(d)
          .filter(([k]) => k !== "scenario" && k !== "status")
          .map(([k, v]) => `${k}: ${v}`)
          .join(" · ");
        tr.innerHTML = `<td><strong>${d.scenario}</strong></td><td>${details}</td><td><code>${d.status}</code></td>`;
        degTbody.appendChild(tr);
      });

      // Clay v1.5 Embeddings & Ablation
      const emb = er.embedding_analysis || {};
      const abl = emb.ablation || {};
      document.getElementById("clay-summary").textContent =
        `Model: ${emb.model_name || "clay-v1.5"} (${emb.vector_backend || "numpy_ip"}, S2: ${emb.s2_data_source || "simulated"}) | ` +
        `Change-vs-SAR AUC: ${emb.embedding_change_vs_sar_auc ?? "N/A"} | ` +
        `Ablation AUC (without prior -> with prior): ${abl.auc_without_prior ?? "N/A"} -> ${abl.auc_with_prior ?? "N/A"} | ` +
        `Ranking changed: ${abl.ranking_changed} | Held-out wards: ${(emb.held_out_wards || []).join(", ")}`;
      const clayTbody = document.getElementById("clay-tbody");
      (emb.vulnerability_clusters || []).forEach((c) => {
        const tr = document.createElement("tr");
        const prior = (emb.lookalike_prior || {})[c.zone_id] ?? "N/A";
        tr.innerHTML = `<td><strong>${c.zone_id}</strong></td><td><code>${c.h3_cell}</code></td><td>${prior}</td><td>${c.cluster}</td><td>${c.score}</td>`;
        clayTbody.appendChild(tr);
      });
    }
    if (DATA.plan.recommendations.length > 0) {
      const top = DATA.plan.recommendations[0];
      document.getElementById("kpi-top").textContent = top.zone_name;
      document.getElementById("kpi-top-sub").textContent =
        "Score " + top.priority_score + "/100 · " + top.accessibility_status;
    }

    // Tab switching
    const tabs = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".panel");
    function switchTab(tabId) {
      tabs.forEach((b) => {
        const active = b.id === tabId;
        b.setAttribute("aria-selected", active ? "true" : "false");
        const target = document.getElementById(b.getAttribute("aria-controls"));
        target.classList.toggle("active", active);
      });
      if (tabId === "tab-map" && window._aegisMap) {
        setTimeout(() => window._aegisMap.invalidateSize(), 60);
      }
    }
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        switchTab(btn.id);
        statusText.textContent = "Switched to " + btn.textContent + ".";
      });
    });

    // Leaflet Map with Street + Satellite Basemaps
    const map = L.map("map").setView([DATA.origin.lat, DATA.origin.lon], 17);
    window._aegisMap = map;
    const osmBase = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 20
    }).addTo(map);
    const satBase = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Tiles &copy; Esri", maxZoom: 20 }
    );
    L.control.layers({ "Street Map": osmBase, "Satellite Imagery": satBase }).addTo(map);

    // Map Overlays
    const layerDefs = [];
    if (DATA.flood_geojson) {
      const floodLayer = L.geoJSON(DATA.flood_geojson, {
        style: { color: "#0072b2", weight: 2, fillColor: "#0072b2", fillOpacity: 0.28 }
      }).bindPopup("SAR-derived Flood Extent").addTo(map);
      layerDefs.push({ name: "Flood Extent", color: "#0072b2", layer: floodLayer });
    }

    const zoneGroup = L.layerGroup().addTo(map);
    const zoneCircles = {};
    DATA.zones.forEach((z) => {
      const rec = DATA.plan.recommendations.find((r) => r.zone_id === z.zone_id);
      const col = rec && rec.rank === 1 ? "#d55e00" : "#475569";
      const circle = L.circle([z.lat, z.lon], {
        radius: z.radius_m,
        color: col,
        weight: 2,
        dashArray: "5,5",
        fillOpacity: 0.06
      }).bindPopup(`<strong>${z.zone_name} (${z.zone_id})</strong><br/>Score: ${rec ? rec.priority_score : "N/A"}/100`).addTo(zoneGroup);
      zoneCircles[z.zone_id] = circle;
    });
    layerDefs.push({ name: "Priority Zones", color: "#d55e00", layer: zoneGroup });

    const uavLayer = L.polyline(DATA.uav_path, { color: "#0f172a", weight: 2, dashArray: "6,4" })
      .bindPopup("UAV Flight Path").addTo(map);
    layerDefs.push({ name: "UAV Path", color: "#0f172a", layer: uavLayer });

    const roadGroup = L.layerGroup().addTo(map);
    DATA.blocked_edges.forEach(([u, v]) => {
      const nu = DATA.road_nodes[u], nv = DATA.road_nodes[v];
      L.polyline([[nu.lat, nu.lon], [nv.lat, nv.lon]], { color: "#cc79a7", weight: 4 })
        .bindPopup("Blocked road: " + u + " to " + v).addTo(roadGroup);
    });
    DATA.passable_edges.forEach(([u, v]) => {
      const nu = DATA.road_nodes[u], nv = DATA.road_nodes[v];
      L.polyline([[nu.lat, nu.lon], [nv.lat, nv.lon]], { color: "#64748b", weight: 2 })
        .bindPopup("Passable road: " + u + " to " + v).addTo(roadGroup);
    });
    layerDefs.push({ name: "Roads (Blocked/Open)", color: "#cc79a7", layer: roadGroup });

    const detGroup = L.markerClusterGroup({ maxClusterRadius: 28 }).addTo(map);
    const ellipseGroup = L.layerGroup().addTo(map);
    const detMarkers = {};
    const clsMeta = {
      person: { color: "#d55e00", glyph: "P", cls: "cls-person" },
      two_wheeler: { color: "#0891b2", glyph: "2W", cls: "cls-two_wheeler" },
      auto_rickshaw: { color: "#eab308", glyph: "AR", cls: "cls-auto_rickshaw" },
      car: { color: "#e69f00", glyph: "C", cls: "cls-car" },
      bus: { color: "#9333ea", glyph: "BU", cls: "cls-bus" },
      truck: { color: "#16a34a", glyph: "TR", cls: "cls-truck" },
      boat: { color: "#0f172a", glyph: "BT", cls: "cls-boat" },
      building: { color: "#7c3aed", glyph: "B", cls: "cls-building" }
    };

    const nomCov = ((DATA.eval_results || {}).georeferencing || {}).monte_carlo
      ? DATA.eval_results.georeferencing.monte_carlo.nominal_covariance
      : { sigma_east_m: 1.4, sigma_north_m: 1.3 };
    const rx95 = 2.4477 * (nomCov.sigma_east_m || 1.4);
    const ry95 = 2.4477 * (nomCov.sigma_north_m || 1.3);

    function makeErrorEllipse(lat, lon, rxM, ryM) {
      const pts = [];
      const cosLat = Math.max(0.1, Math.cos(lat * Math.PI / 180));
      for (let i = 0; i < 24; i++) {
        const a = (i / 24) * Math.PI * 2;
        const dLat = (ryM * Math.sin(a)) / 111320.0;
        const dLon = (rxM * Math.cos(a)) / (111320.0 * cosLat);
        pts.push([lat + dLat, lon + dLon]);
      }
      return L.polygon(pts, {
        color: "#475569",
        weight: 1,
        dashArray: "3,3",
        fillColor: "#94a3b8",
        fillOpacity: 0.14
      });
    }

    DATA.detections.forEach((d) => {
      const meta = clsMeta[d.class] || { color: "#1e293b", glyph: "?", cls: "cls-building" };
      const icon = L.divIcon({
        className: "",
        html: `<div class="cls-icon ${meta.cls}" style="width:22px;height:22px;">${meta.glyph}</div>`,
        iconSize: [22, 22],
        iconAnchor: [11, 11]
      });
      const gemTxt = d.verified_by_gemini === null || d.verified_by_gemini === undefined
        ? "null (high conf / unqueried)"
        : String(d.verified_by_gemini);
      const m = L.marker([d.lat, d.lon], { icon }).bindPopup(
        `<strong>${d.id}</strong> (${d.class})<br/>Track ID: #${d.track_id} | Conf: ${d.confidence}<br/>Lat/Lon: ${d.lat}, ${d.lon}<br/>Time: ${d.timestamp_utc} (f${d.frame})<br/>verified_by_gemini: <code>${gemTxt}</code>`
      );
      m.on("click", () => {
        setReplayFrame(Math.min(d.frame, DATA.uav_frames.length - 1));
        statusText.textContent = "Detection " + d.id + " (" + d.class + ") synced video to frame " + d.frame + " (" + d.timestamp_utc + ").";
      });
      detGroup.addLayer(m);
      detMarkers[d.id] = m;

      makeErrorEllipse(d.lat, d.lon, rx95, ry95)
        .bindPopup(`95% Error Ellipse (${d.id}): ±${rx95.toFixed(2)}m E, ±${ry95.toFixed(2)}m N`)
        .addTo(ellipseGroup);
    });
    layerDefs.push({ name: "Person / Vehicles / Boats / Bldgs (8-cls)", color: "#d55e00", layer: detGroup });
    layerDefs.push({ name: "95% Error Ellipses", color: "#64748b", layer: ellipseGroup });

    const routeGroup = L.layerGroup().addTo(map);
    DATA.facilities.forEach((f) => {
      L.marker([f.lat, f.lon]).bindPopup(`<strong>${f.name}</strong> (${f.type})`).addTo(routeGroup);
    });
    DATA.plan.recommendations.forEach((rec) => {
      if (rec.route_coords && rec.route_coords.length >= 2) {
        L.polyline(rec.route_coords, { color: "#009e73", weight: 4 })
          .bindPopup(`Route to #${rec.rank} ${rec.zone_name} (${rec.route_distance_m} m)`).addTo(routeGroup);
      }
    });
    layerDefs.push({ name: "Routes & Facilities", color: "#009e73", layer: routeGroup });

    // Render interactive Layer Toggles in Dock
    const toggleBox = document.getElementById("layer-toggles");
    layerDefs.forEach((ld) => {
      const lbl = document.createElement("label");
      lbl.className = "layer-toggle";
      lbl.innerHTML = `<input type="checkbox" checked /> <span class="swatch" style="background:${ld.color}"></span> <span>${ld.name}</span>`;
      const cb = lbl.querySelector("input");
      cb.addEventListener("change", () => {
        if (cb.checked) map.addLayer(ld.layer);
        else map.removeLayer(ld.layer);
      });
      toggleBox.appendChild(lbl);
    });

    // Live UAV Drone Marker synced with Replay Scrubber
    const uavMarker = L.circleMarker([DATA.uav_frames[0].lat, DATA.uav_frames[0].lon], {
      radius: 8,
      color: "#ffffff",
      weight: 2,
      fillColor: "#0f172a",
      fillOpacity: 1
    }).bindPopup("Live UAV Position").addTo(map);

    const frameSlider = document.getElementById("frame-slider");
    const replayImg = document.getElementById("replay-img");
    const frameLabel = document.getElementById("frame-label");
    const btnPlay = document.getElementById("btn-play");
    frameSlider.max = Math.max(0, DATA.uav_frames.length - 1);

    function setReplayFrame(idx) {
      const f = DATA.uav_frames[idx];
      if (!f) return;
      frameSlider.value = idx;
      replayImg.src = "/api/frame/" + f.frame;
      frameLabel.textContent = "Frame " + f.frame + " · Alt " + f.alt.toFixed(1) + "m";
      uavMarker.setLatLng([f.lat, f.lon]);
    }
    frameSlider.addEventListener("input", () => setReplayFrame(parseInt(frameSlider.value, 10)));

    let playTimer = null;
    btnPlay.addEventListener("click", () => {
      if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
        btnPlay.textContent = "Play";
        return;
      }
      btnPlay.textContent = "Pause";
      playTimer = setInterval(() => {
        let next = parseInt(frameSlider.value, 10) + 1;
        if (next >= DATA.uav_frames.length) next = 0;
        setReplayFrame(next);
      }, 120);
    });

    // SAR Pre/Post Compare Slider
    const sarSlider = document.getElementById("sar-slider");
    const sarPostImg = document.getElementById("sar-post-img");
    const sarLabel = document.getElementById("sar-label");
    sarSlider.addEventListener("input", () => {
      const v = parseInt(sarSlider.value, 10);
      sarPostImg.style.opacity = (v / 100).toFixed(2);
      sarLabel.textContent = v === 0 ? "Pre-flood 100%" : v === 100 ? "Post-flood 100%" : "Post-flood " + v + "%";
    });

    // Zoom to fit all mission detections & zones
    function zoomToMission() {
      const pts = DATA.detections.map((d) => [d.lat, d.lon]);
      DATA.zones.forEach((z) => pts.push([z.lat, z.lon]));
      if (pts.length > 0) map.fitBounds(pts, { padding: [32, 32] });
    }
    document.getElementById("btn-zoom-fit").addEventListener("click", zoomToMission);
    zoomToMission();

    // Priority Weight Legend + Evidence Drawer + Plan Tab
    const wLegend = document.getElementById("weight-legend");
    if (DATA.plan.recommendations.length > 0) {
      const w = DATA.plan.recommendations[0].score_breakdown.weights || {};
      wLegend.innerHTML = `
        <span><span class="swatch" style="background:#d55e00"></span>People (${w.people_detected ?? 0.30})</span>
        <span><span class="swatch" style="background:#e69f00"></span>Vuln (${w.vulnerability_facilities ?? 0.22})</span>
        <span><span class="swatch" style="background:#0072b2"></span>Flood (${w.flood_severity ?? 0.23})</span>
        <span><span class="swatch" style="background:#cc79a7"></span>Access (${w.inaccessibility ?? 0.15})</span>
        <span><span class="swatch" style="background:#009e73"></span>HAND (${w.hand_susceptibility ?? 0.10})</span>`;
    }

    const drawer = document.getElementById("evidence-drawer");
    const drawerTitle = document.getElementById("drawer-title");
    const drawerBody = document.getElementById("drawer-body");
    function closeDrawer() {
      drawer.classList.remove("open");
      drawer.setAttribute("aria-hidden", "true");
    }
    document.getElementById("drawer-close").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

    function openZoneDrawer(rec) {
      const bd = rec.score_breakdown;
      const sens = (DATA.eval_results || {}).sensitivity || {};
      const sensTxt = sens.perturbation_pct
        ? `±${sens.perturbation_pct}% weight sweep (${sens.scenarios_tested} scenarios): ` +
          (sens.ranking_changed_any ? `${sens.scenarios_with_rank_change} rank change(s)` : "ranking unchanged")
        : "Sensitivity data unavailable";
      const evButtons = (rec.evidence_ids || []).map(
        (id) => `<button type="button" class="btn-sm ev-jump" data-det="${id}" style="margin:2px 4px 2px 0;">${id}</button>`
      ).join("") || '<span class="ev-chip">SAR_FLOOD_MASK</span>';
      const alloc = rec.allocated_resources || {};
      drawerTitle.textContent = `#${rec.rank} ${rec.zone_name} (${rec.priority_score}/100)`;
      drawerBody.innerHTML = `
        <div class="drawer-section">
          <h3>Impact Summary</h3>
          <p><strong>People detected:</strong> ${rec.people_detected} (Exposed pop: ${rec.population_exposed})</p>
          <p><strong>Flooded buildings:</strong> ${rec.flooded_buildings} &middot; <strong>Blocked roads:</strong> ${rec.blocked_roads}</p>
          <p><strong>Access:</strong> ${rec.accessibility_status.replace("_", " ")} from ${rec.nearest_facility}</p>
        </div>
        <div class="drawer-section">
          <h3>Score Breakdown &amp; HAND Susceptibility</h3>
          <p>People: <strong>${bd.people_score}</strong> &middot; Vuln: <strong>${bd.vulnerability_score}</strong> &middot; Flood: <strong>${bd.flood_score}</strong> &middot; Access: <strong>${bd.inaccessibility_score}</strong> &middot; HAND: <strong>${bd.hand_score ?? 0}</strong></p>
          <p><strong>Mean HAND:</strong> ${rec.mean_hand_m ?? "N/A"} m (Susceptibility prior: ${rec.hand_susceptibility ?? 0})</p>
          ${rec.why_ranked_above_next ? `<p><em>${rec.why_ranked_above_next}</em></p>` : ""}
          <p><strong>Sensitivity:</strong> ${sensTxt}</p>
        </div>
        <div class="drawer-section">
          <h3>Concrete Action &amp; Resource Allocation</h3>
          <p><strong>ETA:</strong> ${rec.eta_minutes ?? "N/A"} min (${rec.eta_assumptions || ""})</p>
          <p><strong>Allocated units:</strong> Boats ${alloc.rescue_boats || 0}, Airlift ${alloc.airlift_sorties || 0}, Medical ${alloc.medical_units || 0}, Road Crews ${alloc.road_crews || 0}</p>
          <p>${rec.resource_deployment.join("<br/>")}</p>
        </div>
        <div class="drawer-section">
          <h3>Linked Detection Evidence (click to locate &amp; seek video)</h3>
          <div>${evButtons}</div>
        </div>
        <div class="drawer-section">
          <h3>Operational Rationale</h3>
          <p>${rec.rationale}</p>
        </div>`;
      drawerBody.querySelectorAll(".ev-jump").forEach((b) => {
        b.addEventListener("click", () => {
          const detId = b.getAttribute("data-det");
          const d = DATA.detections.find((x) => x.id === detId);
          if (d) {
            map.setView([d.lat, d.lon], 19);
            if (detMarkers[d.id]) detMarkers[d.id].openPopup();
            setReplayFrame(Math.min(d.frame, DATA.uav_frames.length - 1));
          }
        });
      });
      drawer.classList.add("open");
      drawer.setAttribute("aria-hidden", "false");
    }

    const sbZones = document.getElementById("sidebar-zones");
    const planContainer = document.getElementById("plan-container");
    DATA.plan.recommendations.forEach((rec) => {
      const bd = rec.score_breakdown;
      const zObj = DATA.zones.find((z) => z.zone_id === rec.zone_id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "zone-btn";
      btn.innerHTML = `
        <div class="zone-head">
          <span>#${rec.rank} ${rec.zone_name}</span>
          <span>${rec.priority_score}/100</span>
        </div>
        <div class="score-bar" title="People ${bd.people_score} | Vulnerability ${bd.vulnerability_score} | Flood ${bd.flood_score} | Inaccessibility ${bd.inaccessibility_score}">
          <span style="width:${bd.people_score}%;background:#d55e00"></span>
          <span style="width:${bd.vulnerability_score}%;background:#e69f00"></span>
          <span style="width:${bd.flood_score}%;background:#0072b2"></span>
          <span style="width:${bd.inaccessibility_score}%;background:#cc79a7"></span>
        </div>
        <p class="zone-meta">
          <span class="access-pill acc-${rec.accessibility_status}">${rec.accessibility_status.replace("_", " ")}</span>
          ETA ${rec.eta_minutes ?? "N/A"}m &middot; ${rec.nearest_facility}
        </p>`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".zone-btn").forEach((el) => el.classList.remove("selected"));
        btn.classList.add("selected");
        if (zObj) {
          map.setView([zObj.lat, zObj.lon], 18);
          if (zoneCircles[rec.zone_id]) zoneCircles[rec.zone_id].openPopup();
        }
        openZoneDrawer(rec);
        statusText.textContent = "Opened evidence drawer for " + rec.zone_name + " (Rank #" + rec.rank + ").";
      });
      sbZones.appendChild(btn);

      const zonesTbody = document.getElementById("zones-tbody");
      const zTr = document.createElement("tr");
      zTr.innerHTML = `<td>#${rec.rank}</td><td><strong>${rec.zone_name}</strong> (${rec.zone_id})</td><td>${rec.priority_score}</td><td>${rec.accessibility_status}</td><td>${rec.people_detected}</td><td>${rec.flooded_buildings}</td><td>${rec.blocked_roads}</td><td>${rec.eta_minutes ?? "N/A"}</td>`;
      zonesTbody.appendChild(zTr);

      const card = document.createElement("div");
      card.className = "plan-entry";
      const chips = (rec.evidence_ids || []).map((id) => `<span class="ev-chip">${id}</span>`).join("");
      const reviewBadge = rec.needs_human_review
        ? `<span class="badge-type type-synthetic" style="margin-left:8px;">Needs Human Review</span>`
        : "";
      card.innerHTML = `<h3>Rank #${rec.rank}: ${rec.zone_name} (${rec.zone_id}) — ${rec.priority_score}/100 ${reviewBadge}</h3>
        <p><strong>Score Breakdown:</strong> People ${bd.people_score} &middot; Vulnerability ${bd.vulnerability_score} &middot; Flood ${bd.flood_score} &middot; Inaccessibility ${bd.inaccessibility_score}</p>
        <p><strong>ETA:</strong> ${rec.eta_minutes ?? "N/A"} min (${rec.eta_assumptions || ""})</p>
        <p><strong>Resources:</strong> ${rec.resource_deployment.join(" &middot; ")}</p>
        <p><strong>Evidence IDs:</strong> ${chips || '<span class="ev-chip">SAR_FLOOD_MASK</span>'}</p>
        <p>${rec.rationale}</p>
        ${rec.why_ranked_above_next ? `<p><em>${rec.why_ranked_above_next}</em></p>` : ""}
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px;">
          <input type="text" class="audit-reason" placeholder="Reason for approve/reject..." style="flex:1;min-width:200px;padding:5px 8px;border:1px solid var(--border);border-radius:6px;" />
          <button type="button" class="btn-sm btn-approve" style="background:#009e73;color:#fff;border-color:#009e73;">Approve</button>
          <button type="button" class="btn-sm btn-reject" style="background:#d55e00;color:#fff;border-color:#d55e00;">Reject</button>
        </div>`;
      const reasonInput = card.querySelector(".audit-reason");
      async function submitAudit(decision) {
        const reason = reasonInput.value.trim() || (decision === "approved" ? "Verified by operator" : "Flagged by operator");
        try {
          const res = await fetch("/api/audit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ zone_id: rec.zone_id, rank: rec.rank, decision, reason })
          });
          if (res.ok) {
            statusText.textContent = "Recorded " + decision + " for " + rec.zone_id + ".";
            reasonInput.value = "";
            loadAuditLog();
          }
        } catch (e) {
          statusText.textContent = "Audit API unavailable in static file mode.";
        }
      }
      card.querySelector(".btn-approve").addEventListener("click", () => submitAudit("approved"));
      card.querySelector(".btn-reject").addEventListener("click", () => submitAudit("rejected"));
      planContainer.appendChild(card);
    });

    // Field Summary (English + Tamil)
    const fsBox = document.getElementById("field-summary-box");
    if (DATA.field_summary) {
      const fs = DATA.field_summary;
      fsBox.innerHTML = `
        <h3>Field Summary (Validated against plan.json: ${fs.numbers_validated ? "PASS" : "FAIL"})</h3>
        <p><strong>English:</strong> ${fs.english}</p>
        <p><strong>தமிழ் (Tamil):</strong> ${fs.tamil}</p>`;
    } else {
      fsBox.style.display = "none";
    }

    async function loadAuditLog() {
      const tbody = document.getElementById("audit-tbody");
      try {
        const res = await fetch("/api/audit");
        if (!res.ok) return;
        const data = await res.json();
        tbody.innerHTML = "";
        (data.entries || []).forEach((e) => {
          const tr = document.createElement("tr");
          tr.innerHTML = `<td>${e.timestamp_utc}</td><td>${e.zone_id}</td><td>#${e.rank}</td><td><strong>${e.decision}</strong></td><td>${e.reason}</td><td>${e.reviewer}</td>`;
          tbody.appendChild(tr);
        });
      } catch (e) {}
    }
    loadAuditLog();

    // Filterable Detections Table
    const detTbody = document.getElementById("detections-tbody");
    const filterCls = document.getElementById("filter-class");
    const filterSearch = document.getElementById("filter-search");
    const tableCount = document.getElementById("table-count");

    function renderTable() {
      const cls = filterCls.value;
      const q = filterSearch.value.trim().toLowerCase();
      detTbody.innerHTML = "";
      let shown = 0;
      DATA.detections.forEach((d) => {
        if (cls !== "all" && d.class !== cls) return;
        if (q && !d.id.toLowerCase().includes(q) && !String(d.track_id).includes(q)) return;
        shown++;
        const tr = document.createElement("tr");
        tr.className = "clickable-row";
        tr.innerHTML = `<td><strong>${d.id}</strong></td><td>${d.class}</td><td>#${d.track_id}</td><td>${d.confidence}</td><td>${d.lat}</td><td>${d.lon}</td><td>${d.frame}</td><td>${d.timestamp_utc}</td>`;
        tr.addEventListener("click", () => {
          switchTab("tab-map");
          map.setView([d.lat, d.lon], 19);
          if (detMarkers[d.id]) detMarkers[d.id].openPopup();
          setReplayFrame(Math.min(d.frame, DATA.uav_frames.length - 1));
          statusText.textContent = "Located " + d.id + " (" + d.class + ") on map and synced UAV frame " + d.frame + ".";
        });
        detTbody.appendChild(tr);
      });
      tableCount.textContent = "Showing " + shown + " of " + DATA.detections.length + " detections";
    }
    filterCls.addEventListener("change", renderTable);
    filterSearch.addEventListener("input", renderTable);
    renderTable();

    // Agent Trace Table
    const traceTbody = document.getElementById("trace-tbody");
    DATA.trace.forEach((ev) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${ev.timestamp_utc}</td><td><strong>${ev.agent}</strong></td><td><code>${ev.tool}</code></td><td><code>${ev.model_name}</code></td><td>${ev.duration_ms} ms</td><td>${ev.input_tokens}/${ev.output_tokens}</td><td>${ev.offline_fallback ? "Yes" : "No"}</td><td><code>${JSON.stringify(ev.inputs_summary)}</code></td><td><code>${JSON.stringify(ev.outputs_summary)}</code></td><td>${ev.status}</td>`;
      traceTbody.appendChild(tr);
    });

    // Run Sample Mission Button
    document.getElementById("btn-run-sample").addEventListener("click", async () => {
      statusText.textContent = "Running end-to-end sample mission pipeline...";
      try {
        const res = await fetch("/api/run-sample", { method: "POST" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const info = await res.json();
        statusText.textContent =
          "Mission complete: " + info.detections_count + " detections, mean georef error " +
          info.georef_mean_error_m + " m, top zone " + info.top_zone + ".";
      } catch (err) {
        statusText.textContent = "Offline static mode: sample mission results are already preloaded.";
      }
    });
  </script>
</body>
</html>
"""
