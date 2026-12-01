"""ByteTrack-style two-stage IoU multi-object tracker with per-track aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field

from perception.detector import RawDetection, _iou
from schemas import DetectionClass


@dataclass
class TrackState:
    track_id: int
    class_name: DetectionClass
    bbox_px: tuple[float, float, float, float]
    confidence: float
    last_frame: int
    hits: int = 1
    age: int = 0
    best_frame: int = 0
    best_bbox_px: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    best_confidence: float = 0.0
    history: list[tuple[int, tuple[float, float, float, float], float]] = field(
        default_factory=list
    )


@dataclass(frozen=True)
class TrackedObject:
    """Single-frame tracked detection."""

    track_id: int
    class_name: DetectionClass
    confidence: float
    bbox_px: tuple[float, float, float, float]
    frame: int


class ByteTracker:
    """Two-stage association tracker (high-conf first, low-conf second)."""

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.25,
        iou_thresh: float = 0.2,
        max_lost_frames: int = 12,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_lost_frames = max_lost_frames
        self._next_id = 1
        self.active_tracks: list[TrackState] = []
        self.finished_tracks: list[TrackState] = []

    def update(self, frame_idx: int, detections: list[RawDetection]) -> list[TrackedObject]:
        """Update tracks with current frame detections and return active tracked objects."""
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        matched_track_ids: set[int] = set()
        outputs: list[TrackedObject] = []

        # Stage 1: match high-confidence detections
        unmatched_high: list[RawDetection] = []
        for det in high_dets:
            best_t = self._find_best_track(det, matched_track_ids)
            if best_t is not None:
                self._update_track(best_t, det, frame_idx)
                matched_track_ids.add(best_t.track_id)
                outputs.append(
                    TrackedObject(
                        best_t.track_id, det.class_name, det.confidence, det.bbox_px, frame_idx
                    )
                )
            else:
                unmatched_high.append(det)

        # Stage 2: match remaining active tracks with low-confidence detections
        for det in low_dets:
            best_t = self._find_best_track(det, matched_track_ids)
            if best_t is not None:
                self._update_track(best_t, det, frame_idx)
                matched_track_ids.add(best_t.track_id)
                outputs.append(
                    TrackedObject(
                        best_t.track_id, det.class_name, det.confidence, det.bbox_px, frame_idx
                    )
                )

        # Initialize new tracks for unmatched high-confidence detections
        for det in unmatched_high:
            tid = self._next_id
            self._next_id += 1
            t = TrackState(
                track_id=tid,
                class_name=det.class_name,
                bbox_px=det.bbox_px,
                confidence=det.confidence,
                last_frame=frame_idx,
                best_frame=frame_idx,
                best_bbox_px=det.bbox_px,
                best_confidence=det.confidence,
                history=[(frame_idx, det.bbox_px, det.confidence)],
            )
            self.active_tracks.append(t)
            outputs.append(
                TrackedObject(tid, det.class_name, det.confidence, det.bbox_px, frame_idx)
            )

        # Retire stale tracks
        still_active: list[TrackState] = []
        for t in self.active_tracks:
            if t.track_id not in matched_track_ids:
                t.age += 1
            if t.age <= self.max_lost_frames:
                still_active.append(t)
            else:
                self.finished_tracks.append(t)
        self.active_tracks = still_active
        return outputs

    def _find_best_track(self, det: RawDetection, matched_ids: set[int]) -> TrackState | None:
        best_score = self.iou_thresh
        best_track: TrackState | None = None
        for t in self.active_tracks:
            if t.track_id in matched_ids or t.class_name != det.class_name:
                continue
            score = _iou(t.bbox_px, det.bbox_px)
            if score >= best_score:
                best_score = score
                best_track = t
        return best_track

    @staticmethod
    def _update_track(t: TrackState, det: RawDetection, frame_idx: int) -> None:
        t.bbox_px = det.bbox_px
        t.confidence = det.confidence
        t.last_frame = frame_idx
        t.hits += 1
        t.age = 0
        t.history.append((frame_idx, det.bbox_px, det.confidence))
        if det.confidence >= t.best_confidence:
            t.best_confidence = det.confidence
            t.best_frame = frame_idx
            t.best_bbox_px = det.bbox_px

    def all_tracks(self, min_hits: int = 2) -> list[TrackState]:
        """Return all tracks meeting minimum hit count for per-track aggregation."""
        return [t for t in (self.finished_tracks + self.active_tracks) if t.hits >= min_hits]
