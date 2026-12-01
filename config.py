"""Central configuration for AEGIS-Geo Disaster Assessment & Response System."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PriorityWeights:
    """Configurable weights for deterministic priority scoring (sum = 1.0)."""

    people_detected: float = 0.30
    vulnerability_facilities: float = 0.22
    flood_severity: float = 0.23
    inaccessibility: float = 0.15
    hand_susceptibility: float = 0.10


@dataclass(frozen=True)
class ClayConfig:
    """Config-selectable geospatial foundation embedding model (Clay v1.5)."""

    model_name: str = field(default_factory=lambda: os.getenv("AEGIS_EMBEDDING_MODEL", "clay-v1.5"))
    h3_resolution: int = 9
    embedding_dim: int = 64


@dataclass(frozen=True)
class AvailableResources:
    """Hard cap on deployable emergency resources and stated ETA assumptions."""

    rescue_boats: int = 4
    airlift_sorties: int = 2
    medical_units: int = 3
    road_crews: int = 3
    boat_speed_kmh: float = 18.0
    airlift_speed_kmh: float = 120.0
    road_speed_kmh: float = 35.0
    dispatch_prep_min: float = 8.0


@dataclass(frozen=True)
class GeminiConfig:
    """Gemini API configuration loaded from environment variables."""

    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    orchestrator_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    )
    vision_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_VISION_MODEL", "gemini-3.1-flash-lite")
    )
    spatial_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_SPATIAL_MODEL", "gemini-robotics-er-2-preview")
    )
    offline_fallback: bool = field(
        default_factory=lambda: os.getenv("AEGIS_OFFLINE_FALLBACK", "true").lower() == "true"
    )
    cache_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("AEGIS_CACHE_DIR", str(BASE_DIR / ".cache" / "gemini"))
        )
    )
    temperature: float = 0.1
    max_output_tokens: int = 1024


@dataclass(frozen=True)
class RuntimeConfig:
    """Pipeline runtime and edge optimization settings."""

    frame_stride: int = field(default_factory=lambda: int(os.getenv("AEGIS_FRAME_STRIDE", "2")))
    keyframe_stride: int = field(
        default_factory=lambda: int(os.getenv("AEGIS_KEYFRAME_STRIDE", "10"))
    )
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("AEGIS_MAX_UPLOAD_MB", "50")))
    data_dir: Path = BASE_DIR / "data"
    outputs_dir: Path = BASE_DIR / "outputs"
    prompts_dir: Path = BASE_DIR / "prompts"
    chennai_config_path: Path = BASE_DIR / "config" / "chennai.yaml"
    commit_hash: str = field(default_factory=lambda: os.getenv("AEGIS_COMMIT_HASH", "dev"))
    weights: PriorityWeights = field(default_factory=PriorityWeights)
    resources: AvailableResources = field(default_factory=AvailableResources)
    clay: ClayConfig = field(default_factory=ClayConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)


def get_config() -> RuntimeConfig:
    """Return a fresh RuntimeConfig reflecting current environment variables."""
    return RuntimeConfig()
