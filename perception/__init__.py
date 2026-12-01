"""Onboard offline perception package: tiled aerial detection, ByteTrack tracking, and aggregation."""

from perception.detector import AerialDetector, RawDetection
from perception.pipeline import run_onboard_perception
from perception.tracker import ByteTracker, TrackedObject

__all__ = [
    "AerialDetector",
    "ByteTracker",
    "RawDetection",
    "TrackedObject",
    "run_onboard_perception",
]
