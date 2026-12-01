# Disaster Response Plan — CHENNAI_MICHAUNG_2023

- **Generated:** 2026-12-01T07:31:29.042795Z
- **Model:** `gemini-3.8-flash` (Offline fallback: `True`)
- **Summary:** Assessed 4 zones across 34 tracked UAV detections. Top priority: Velachery (Ward 177) (64.7/100).
- **Detections:** 9 people, 19 vehicles, 6 buildings
- **Flood Impact:** 4 flooded buildings, 4 blocked road segments

## Ranked Priority Recommendations

### Rank #1: Velachery (Ward 177) (`Z1`) — Score 64.7/100 [Needs Human Review]
- **Accessibility:** `isolated` | **Nearest Facility:** Velachery Government Hospital
- **Score Breakdown:** People `18.75`, Vulnerability `0.0`, Flood `20.94`, Inaccessibility `15.0`, HAND `10.0`
- **Evidence IDs:** DET_0001, DET_0088, DET_0057, DET_0033, DET_0015, DET_0128, DET_0253, DET_0075, DET_0061, DET_0303, DET_0308, DET_0099
- **ETA:** 8.6 min (8m prep + 1.20 km airlift @ 120 km/h)
- **Resources:** Deploy 2 swift-water rescue boat(s) for waterborne evacuation, Dispatch 1 helicopter airlift sortie for isolated casualty extraction
- **Rationale:** Velachery (Ward 177) (Z1) scored 64.7/100 with 5 detected people, 100% flood coverage (severity 3/4), and isolated road access from Velachery Government Hospital (evidence: DET_0001, DET_0088, DET_0057, DET_0033, DET_0015).
- **Comparative Ranking:** Ranked +34.3 pts above Pallikaranai Marsh Edge (Ward 189) (Z2) due to higher combined people count (5 vs 4) and flood impact (100% vs 22%).

### Rank #2: Pallikaranai Marsh Edge (Ward 189) (`Z2`) — Score 30.4/100 [Needs Human Review]
- **Accessibility:** `accessible` | **Nearest Facility:** Velachery Government Hospital (108 m)
- **Score Breakdown:** People `15.0`, Vulnerability `0.0`, Flood `7.3`, Inaccessibility `2.25`, HAND `5.84`
- **Evidence IDs:** DET_0119, DET_0137, DET_0146, DET_0118, DET_0159, DET_0163, DET_0098, DET_0034, DET_0109, DET_0307, DET_0309, DET_0326
- **ETA:** 8.2 min (8m prep + 0.11 km road transit @ 35 km/h)
- **Resources:** Dispatch 1 mobile medical & triage unit via passable route
- **Rationale:** Pallikaranai Marsh Edge (Ward 189) (Z2) scored 30.4/100 with 4 detected people, 22% flood coverage (severity 2/4), and accessible road access from Velachery Government Hospital (evidence: DET_0119, DET_0137, DET_0146, DET_0118, DET_0159).
- **Comparative Ranking:** Ranked +17.2 pts above Adyar Canal Bank (Ward 174) (Z3) due to higher combined people count (4 vs 0) and flood impact (22% vs 5%).

### Rank #3: Adyar Canal Bank (Ward 174) (`Z3`) — Score 13.2/100 [Needs Human Review]
- **Accessibility:** `accessible` | **Nearest Facility:** Adyar Corporation Relief Centre (83 m)
- **Score Breakdown:** People `0.0`, Vulnerability `0.0`, Flood `2.75`, Inaccessibility `2.25`, HAND `8.15`
- **Evidence IDs:** SAR_FLOOD_MASK
- **ETA:** 8.1 min (8m prep + 0.08 km road transit @ 35 km/h)
- **Resources:** Assign reconnaissance & relief supply check (no heavy unit required)
- **Rationale:** Adyar Canal Bank (Ward 174) (Z3) scored 13.2/100 with 0 detected people, 5% flood coverage (severity 1/4), and accessible road access from Adyar Corporation Relief Centre (evidence: SAR_FLOOD_MASK).
- **Comparative Ranking:** Ranked +8.1 pts above Saidapet Corridor (Ward 140) (Z4) due to higher combined people count (0 vs 0) and flood impact (5% vs 0%).

### Rank #4: Saidapet Corridor (Ward 140) (`Z4`) — Score 5.1/100 [Needs Human Review]
- **Accessibility:** `accessible` | **Nearest Facility:** Velachery Government Hospital (59 m)
- **Score Breakdown:** People `0.0`, Vulnerability `0.0`, Flood `0.0`, Inaccessibility `2.25`, HAND `2.85`
- **Evidence IDs:** DET_0108, DET_0342
- **ETA:** 8.1 min (8m prep + 0.06 km road transit @ 35 km/h)
- **Resources:** Assign reconnaissance & relief supply check (no heavy unit required)
- **Rationale:** Saidapet Corridor (Ward 140) (Z4) scored 5.1/100 with 0 detected people, 0% flood coverage (severity 0/4), and accessible road access from Velachery Government Hospital (evidence: DET_0108, DET_0342).
