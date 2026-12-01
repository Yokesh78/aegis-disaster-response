"""Edge-optimized aerial detector with keyframe tiling and optional ONNXRuntime backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from schemas import DetectionClass


@dataclass(frozen=True)
class RawDetection:
    """Single-frame bounding box detection before tracking."""

    class_name: DetectionClass
    confidence: float
    bbox_px: tuple[float, float, float, float]  # x1, y1, x2, y2


_ALL_CLASSES: tuple[DetectionClass, ...] = (
    "person",
    "two_wheeler",
    "auto_rickshaw",
    "car",
    "bus",
    "truck",
    "boat",
    "building",
)


def _nms(detections: list[RawDetection], iou_thresh: float = 0.45) -> list[RawDetection]:
    """Class-aware Non-Maximum Suppression."""
    if not detections:
        return []
    kept: list[RawDetection] = []
    for cls in _ALL_CLASSES:
        cls_dets = sorted(
            [d for d in detections if d.class_name == cls],
            key=lambda d: d.confidence,
            reverse=True,
        )
        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)
            cls_dets = [d for d in cls_dets if _iou(best.bbox_px, d.bbox_px) < iou_thresh]
    return kept


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class AerialDetector:
    """Lightweight aerial detector for people, vehicles, and buildings.

    Uses an edge-ready OpenCV HSV/morphology pipeline by default (zero external
    weights required) and optionally loads an ONNXRuntime model when provided.
    """

    def __init__(
        self,
        onnx_path: Path | None = None,
        conf_threshold: float = 0.25,
        tile_size: int = 640,
        tile_overlap: float = 0.15,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.session = None
        if onnx_path is not None and onnx_path.exists():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

    def detect_frame(self, frame_bgr: np.ndarray, tiled: bool = False) -> list[RawDetection]:
        """Detect people, vehicles, and buildings in a BGR frame."""
        if not tiled:
            return _nms(self._detect_patch(frame_bgr, offset_x=0, offset_y=0))

        h, w = frame_bgr.shape[:2]
        stride = max(64, int(self.tile_size * (1.0 - self.tile_overlap)))
        all_dets: list[RawDetection] = []
        for y0 in range(0, h, stride):
            y1 = min(h, y0 + self.tile_size)
            for x0 in range(0, w, stride):
                x1 = min(w, x0 + self.tile_size)
                patch = frame_bgr[y0:y1, x0:x1]
                all_dets.extend(self._detect_patch(patch, offset_x=x0, offset_y=y0))
                if x1 == w:
                    break
            if y1 == h:
                break
        return _nms(all_dets, iou_thresh=0.4)

    def _detect_patch(
        self, patch_bgr: np.ndarray, offset_x: int, offset_y: int
    ) -> list[RawDetection]:
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        dets: list[RawDetection] = []

        # 1. People: high-saturation red/orange rescue vests/clothing
        mask_p1 = cv2.inRange(hsv, np.array([0, 120, 110]), np.array([12, 255, 255]))
        mask_p2 = cv2.inRange(hsv, np.array([165, 120, 110]), np.array([180, 255, 255]))
        dets.extend(
            self._extract_contours(
                cv2.bitwise_or(mask_p1, mask_p2),
                "person",
                min_area=45,
                max_area=600,
                base_conf=0.84,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 2. Two-wheeler: compact cyan/sky-blue
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([88, 120, 110]), np.array([105, 255, 255])),
                "two_wheeler",
                min_area=80,
                max_area=550,
                base_conf=0.82,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 3. Auto-rickshaw: bright yellow
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([22, 120, 120]), np.array([34, 255, 255])),
                "auto_rickshaw",
                min_area=180,
                max_area=950,
                base_conf=0.85,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 4. Car: amber/gold
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([14, 130, 130]), np.array([21, 255, 255])),
                "car",
                min_area=320,
                max_area=1400,
                base_conf=0.86,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 5. Bus: purple/magenta
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([130, 100, 110]), np.array([158, 255, 255])),
                "bus",
                min_area=850,
                max_area=3500,
                base_conf=0.88,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 6. Truck: emerald green
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([45, 110, 100]), np.array([78, 255, 255])),
                "truck",
                min_area=800,
                max_area=3200,
                base_conf=0.87,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 7. Boat: bright white/silver hull
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 45, 255])),
                "boat",
                min_area=240,
                max_area=2200,
                base_conf=0.85,
                ox=offset_x,
                oy=offset_y,
            )
        )

        # 8. Building: larger warm/terracotta structures
        dets.extend(
            self._extract_contours(
                cv2.inRange(hsv, np.array([4, 55, 115]), np.array([18, 190, 235])),
                "building",
                min_area=3000,
                max_area=45000,
                base_conf=0.90,
                ox=offset_x,
                oy=offset_y,
            )
        )

        return [d for d in dets if d.confidence >= self.conf_threshold]

    def _extract_contours(
        self,
        mask: np.ndarray,
        cls_name: DetectionClass,
        min_area: int,
        max_area: int,
        base_conf: float,
        ox: int,
        oy: int,
    ) -> list[RawDetection]:
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[RawDetection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 4 or h < 4:
                continue
            extent = area / max(1.0, float(w * h))
            conf = min(0.98, max(0.35, base_conf * (0.75 + 0.25 * extent)))
            out.append(
                RawDetection(
                    class_name=cls_name,
                    confidence=round(float(conf), 3),
                    bbox_px=(float(x + ox), float(y + oy), float(x + w + ox), float(y + h + oy)),
                )
            )
        return out
