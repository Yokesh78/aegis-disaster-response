"""Standalone constrained edge benchmark script (4-thread & 2-thread 720p runs)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from geo.georeferencer import Georeferencer
from perception.detector import AerialDetector
from perception.tracker import ByteTracker
from schemas import CameraIntrinsics, UAVTelemetry


def get_rss_mb() -> float:
    """Return current process RSS memory in MB (Windows/Linux portable)."""
    try:
        import resource

        usage = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # type: ignore[attr-defined]
        return round(usage / 1024.0, 2)
    except ImportError:

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
        return 0.0


def _hardware_label() -> str:
    proc = platform.processor() or platform.machine() or "x86_64"
    cores = os.cpu_count() or 1
    return f"{proc} ({cores} logical cores)"


def run_single_benchmark(
    video_path: Path,
    threads: int,
    include_tracking_and_georef: bool,
    intrinsics: CameraIntrinsics | None = None,
    telemetry_by_frame: dict[int, UAVTelemetry] | None = None,
    max_frames: int = 60,
) -> dict[str, Any]:
    """Run one constrained CPU-only 720p benchmark configuration."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    cv2.setNumThreads(threads)

    detector = AerialDetector()
    tracker = ByteTracker() if include_tracking_and_georef else None
    georef = Georeferencer(intrinsics) if (include_tracking_and_georef and intrinsics) else None

    cap = cv2.VideoCapture(str(video_path))
    latencies_ms: list[float] = []
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        dets = detector.detect_frame(frame, tiled=(idx % 10 == 0))
        if tracker is not None:
            tracked = tracker.update(idx, dets)
            if georef is not None and telemetry_by_frame is not None:
                telem = telemetry_by_frame.get(idx)
                if telem is not None:
                    for obj in tracked:
                        cx = 0.5 * (obj.bbox_px[0] + obj.bbox_px[2])
                        cy = 0.5 * (obj.bbox_px[1] + obj.bbox_px[3])
                        try:
                            georef.pixel_to_wgs84(cx, cy, telem, use_attitude=True)
                        except ValueError:
                            pass
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        idx += 1
    cap.release()

    mean_lat = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0
    return {
        "profile": (
            f"CPU {threads}-thread 720p ({'det+track+georef' if include_tracking_and_georef else 'detector-only'})"
        ),
        "hardware": _hardware_label(),
        "compute": "CPU-only",
        "threads": threads,
        "resolution": "1280x720",
        "model": "OpenCV HSV+Morphology" + (" + ByteTrack" if include_tracking_and_georef else ""),
        "precision": "FP32/UINT8",
        "batch_size": 1,
        "includes_tracking_and_georef": include_tracking_and_georef,
        "frames_benchmarked": len(latencies_ms),
        "fps": round(fps, 2),
        "mean_latency_ms": round(mean_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "ram_rss_mb": get_rss_mb(),
    }


def run_edge_suite(
    video_path: Path,
    intrinsics: CameraIntrinsics,
    telemetry_by_frame: dict[int, UAVTelemetry],
) -> list[dict[str, Any]]:
    """Run 4-thread detector-only, 4-thread full onboard, and 2-thread full onboard benchmarks."""
    return [
        run_single_benchmark(video_path, threads=4, include_tracking_and_georef=False),
        run_single_benchmark(
            video_path,
            threads=4,
            include_tracking_and_georef=True,
            intrinsics=intrinsics,
            telemetry_by_frame=telemetry_by_frame,
        ),
        run_single_benchmark(
            video_path,
            threads=2,
            include_tracking_and_georef=True,
            intrinsics=intrinsics,
            telemetry_by_frame=telemetry_by_frame,
        ),
    ]


if __name__ == "__main__":
    from config import get_config
    from run_pipeline import load_telemetry

    cfg = get_config()
    sample = cfg.data_dir / "sample"
    intr = CameraIntrinsics.model_validate_json((sample / "camera_intrinsics.json").read_text())
    _, tmap = load_telemetry(sample / "telemetry.csv")
    print(json.dumps(run_edge_suite(sample / "uav_mission.mp4", intr, tmap), indent=2))
