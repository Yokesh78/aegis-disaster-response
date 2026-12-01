"""Strict Pydantic schemas for all pipeline inputs, outputs, and agent tool calls."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DetectionClass = Literal[
    "person",
    "two_wheeler",
    "auto_rickshaw",
    "car",
    "bus",
    "truck",
    "boat",
    "building",
]
DataSource = Literal["uav", "satellite"]
PositionSource = Literal["uav_telemetry", "android_gnss_log", "navic_api"]


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsics and radial/tangential distortion coefficients."""

    fx: float = Field(..., gt=0, description="Focal length x in pixels")
    fy: float = Field(..., gt=0, description="Focal length y in pixels")
    cx: float = Field(..., ge=0, description="Principal point x in pixels")
    cy: float = Field(..., ge=0, description="Principal point y in pixels")
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    dist_coeffs: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0],
        description="OpenCV distortion coefficients [k1, k2, p1, p2, k3]",
    )


class UAVTelemetry(BaseModel):
    """Per-frame UAV GNSS, altitude, airframe attitude, and gimbal orientation."""

    frame: int = Field(..., ge=0)
    timestamp_utc: str
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    rel_alt_m: float = Field(..., gt=0.0, description="Height above ground level in meters")
    yaw_deg: float = Field(..., description="Airframe heading CW from North in degrees")
    pitch_deg: float = Field(0.0, description="Airframe pitch in degrees")
    roll_deg: float = Field(0.0, description="Airframe roll in degrees")
    gimbal_pitch_deg: float = Field(
        -90.0, description="Gimbal pitch in degrees (-90 is straight down / nadir)"
    )
    gimbal_yaw_deg: float = Field(0.0, description="Gimbal yaw offset in degrees")
    gimbal_roll_deg: float = Field(0.0, description="Gimbal roll in degrees")
    gnss_constellation: str = Field(
        "GPS", description="GNSS constellation (never NavIC unless logged)"
    )
    hdop: float | None = Field(None, ge=0.0)
    fix_accuracy_m: float | None = Field(None, ge=0.0)
    source: PositionSource = "uav_telemetry"


class DetectionRecord(BaseModel):
    """Schema for Deliverable 3: GeoJSON properties and CSV rows."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    track_id: int = Field(..., ge=0)
    class_name: DetectionClass = Field(..., alias="class")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_px: list[float] = Field(..., min_length=4, max_length=4)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    frame: int = Field(..., ge=0)
    timestamp_utc: str
    source: DataSource = "uav"
    verified_by_gemini: bool | None = None

    @field_validator("bbox_px")
    @classmethod
    def validate_bbox(cls, v: list[float]) -> list[float]:
        if v[2] < v[0] or v[3] < v[1]:
            raise ValueError(f"Invalid bbox_px {v}: x2>=x1 and y2>=y1 required")
        return [round(float(x), 2) for x in v]


class GeoJSONFeature(BaseModel):
    """Single GeoJSON Point feature."""

    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: dict[str, Any]


class DetectionsGeoJSON(BaseModel):
    """GeoJSON FeatureCollection for detections.geojson."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[GeoJSONFeature]


class LandmarkPoint(BaseModel):
    """Reference landmark for georeferencing accuracy evaluation."""

    landmark_id: str
    name: str
    frame: int
    u_px: float
    v_px: float
    true_lat: float
    true_lon: float
    gnss_constellation: str = "GPS"
    hdop: float | None = None
    fix_accuracy_m: float | None = None
    source: PositionSource = "uav_telemetry"


class GeorefErrorMetrics(BaseModel):
    """Deliverable 6: Georeferencing accuracy evaluation metrics."""

    sample_size: int
    mean_error_m: float
    median_error_m: float
    rmse_m: float
    p90_error_m: float
    max_error_m: float
    within_10m_count: int
    within_10m_pct: float
    passes_10m_target: bool
    ablation_no_attitude_mean_m: float | None = None
    per_landmark_errors_m: list[dict[str, Any]] = Field(default_factory=list)


class ZoneDamageAssessment(BaseModel):
    """Structured output from DamageAgent (Gemini or deterministic fallback)."""

    zone_id: str
    zone_name: str
    severity: int = Field(
        ..., ge=0, le=4, description="0=None, 1=Minor, 2=Moderate, 3=Major, 4=Catastrophic"
    )
    flood_fraction: float = Field(..., ge=0.0, le=1.0)
    flooded_buildings: int = Field(..., ge=0)
    blocked_roads: int = Field(..., ge=0)
    people_detected: int = Field(..., ge=0)
    vehicles_detected: int = Field(..., ge=0)
    critical_facilities_count: int = Field(..., ge=0)
    population_exposed: int = Field(..., ge=0)
    mean_hand_m: float | None = None
    hand_susceptibility: float = Field(0.0, ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    visual_cues: list[str] = Field(default_factory=list)
    assessed_by: str = "deterministic"


class ScoreBreakdown(BaseModel):
    """Deterministic, auditable priority score breakdown."""

    people_score: float
    vulnerability_score: float
    flood_score: float
    inaccessibility_score: float
    hand_score: float = 0.0
    total_score: float
    weights: dict[str, float]


class ResponseRecommendation(BaseModel):
    """Single ranked action item in plan.json."""

    rank: int = Field(..., ge=1)
    zone_id: str
    zone_name: str
    priority_score: float
    score_breakdown: ScoreBreakdown
    accessibility_status: Literal["accessible", "partially_blocked", "isolated"]
    nearest_facility: str
    route_distance_m: float | None
    route_coords: list[list[float]] = Field(default_factory=list)
    flooded_buildings: int = 0
    blocked_roads: int = 0
    people_detected: int = 0
    population_exposed: int = 0
    mean_hand_m: float | None = None
    hand_susceptibility: float = 0.0
    allocated_resources: dict[str, int] = Field(default_factory=dict)
    eta_minutes: float | None = None
    eta_assumptions: str = ""
    resource_deployment: list[str]
    evidence_ids: list[str]
    rationale: str
    why_ranked_above_next: str | None = None
    needs_human_review: bool = False


class ResponsePlan(BaseModel):
    """Deliverable 5: Explainable response plan (plan.json)."""

    mission_id: str
    generated_utc: str
    model_used: str
    offline_fallback_used: bool
    summary: str
    total_people_detected: int
    total_vehicles_detected: int
    total_buildings_detected: int
    flooded_buildings_total: int
    blocked_road_segments_total: int
    recommendations: list[ResponseRecommendation]


class ToolTraceEvent(BaseModel):
    """Single logged agent tool invocation in trace.jsonl."""

    timestamp_utc: str
    agent: str
    tool: str
    model_name: str = "deterministic"
    inputs_summary: dict[str, Any]
    outputs_summary: dict[str, Any]
    duration_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    offline_fallback: bool = True
    status: Literal["ok", "fallback", "error"]
