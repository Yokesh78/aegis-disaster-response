"""Schema validation tests for DetectionRecord, DetectionsGeoJSON, and ResponsePlan."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas import DetectionRecord, DetectionsGeoJSON, GeoJSONFeature


def test_detection_record_schema_valid() -> None:
    rec = DetectionRecord(
        id="DET_0001",
        track_id=1,
        **{"class": "person"},
        confidence=0.91,
        bbox_px=[10.0, 20.0, 30.0, 45.0],
        lat=12.6915,
        lon=79.9760,
        frame=4,
        timestamp_utc="2026-11-28T07:30:00Z",
        source="uav",
        verified_by_gemini=True,
    )
    dumped = rec.model_dump(by_alias=True)
    assert dumped["class"] == "person"
    assert dumped["verified_by_gemini"] is True

    fc = DetectionsGeoJSON(
        features=[
            GeoJSONFeature(
                geometry={"type": "Point", "coordinates": [rec.lon, rec.lat]},
                properties=dumped,
            )
        ]
    )
    assert fc.type == "FeatureCollection"
    assert len(fc.features) == 1


def test_detection_record_rejects_invalid_bbox() -> None:
    with pytest.raises(ValidationError):
        DetectionRecord(
            id="DET_BAD",
            track_id=1,
            **{"class": "car"},
            confidence=0.8,
            bbox_px=[50.0, 20.0, 30.0, 45.0],  # x2 < x1
            lat=12.69,
            lon=79.97,
            frame=0,
            timestamp_utc="2026-11-28T07:30:00Z",
        )
