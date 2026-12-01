"""Monte Carlo georeferencing noise sweep and error-covariance estimator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from geo.georeferencer import Georeferencer
from schemas import UAVTelemetry


@dataclass(frozen=True)
class NoiseRegime:
    name: str
    gnss_sigma_m: float
    alt_sigma_m: float
    att_sigma_deg: float
    time_offset_s: float


DEFAULT_REGIMES = [
    NoiseRegime("Nominal", 1.2, 0.4, 0.35, 0.02),
    NoiseRegime("Moderate", 2.5, 1.0, 0.80, 0.05),
    NoiseRegime("Degraded", 4.5, 2.0, 1.50, 0.12),
    NoiseRegime("Severe", 7.0, 3.5, 2.50, 0.25),
]


def run_monte_carlo_sweep(
    georef: Georeferencer,
    base_telem: UAVTelemetry,
    trials_per_regime: int = 250,
    uav_speed_mps: float = 12.0,
    seed: int = 123,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Run Monte Carlo perturbation sweep over GNSS, altitude, attitude, and timestamp offset."""
    rng = np.random.default_rng(seed)
    u = float(georef.intrinsics.cx)
    v = float(georef.intrinsics.cy)
    true_e, true_n = georef.pixel_to_enu(u, v, base_telem, use_attitude=True)

    regimes_out: list[dict[str, Any]] = []
    nominal_cov: dict[str, float] = {"sigma_east_m": 1.5, "sigma_north_m": 1.5}

    for idx, reg in enumerate(DEFAULT_REGIMES):
        errs: list[float] = []
        de_list: list[float] = []
        dn_list: list[float] = []
        for _ in range(trials_per_regime):
            dt_err_m = float(rng.normal(0.0, reg.time_offset_s * uav_speed_mps))
            gnss_e = float(rng.normal(0.0, reg.gnss_sigma_m)) + dt_err_m
            gnss_n = float(rng.normal(0.0, reg.gnss_sigma_m))
            noisy_t = base_telem.model_copy(
                update={
                    "rel_alt_m": max(
                        5.0, base_telem.rel_alt_m + float(rng.normal(0.0, reg.alt_sigma_m))
                    ),
                    "yaw_deg": base_telem.yaw_deg + float(rng.normal(0.0, reg.att_sigma_deg)),
                    "pitch_deg": base_telem.pitch_deg + float(rng.normal(0.0, reg.att_sigma_deg)),
                    "roll_deg": base_telem.roll_deg + float(rng.normal(0.0, reg.att_sigma_deg)),
                }
            )
            est_e, est_n = georef.pixel_to_enu(u, v, noisy_t, use_attitude=True)
            de = (est_e + gnss_e) - true_e
            dn = (est_n + gnss_n) - true_n
            de_list.append(de)
            dn_list.append(dn)
            errs.append(float(np.hypot(de, dn)))

        arr = np.array(errs, dtype=np.float64)
        within_10 = round(100.0 * float(np.sum(arr <= 10.0)) / trials_per_regime, 2)
        if idx == 0:
            nominal_cov = {
                "sigma_east_m": round(float(np.std(de_list)), 3),
                "sigma_north_m": round(float(np.std(dn_list)), 3),
            }
        regimes_out.append(
            {
                "regime": reg.name,
                "trials": trials_per_regime,
                "gnss_sigma_m": reg.gnss_sigma_m,
                "alt_sigma_m": reg.alt_sigma_m,
                "att_sigma_deg": reg.att_sigma_deg,
                "time_offset_s": reg.time_offset_s,
                "mean_m": round(float(np.mean(arr)), 3),
                "median_m": round(float(np.median(arr)), 3),
                "rmse_m": round(float(np.sqrt(np.mean(arr**2))), 3),
                "p90_m": round(float(np.percentile(arr, 90)), 3),
                "within_10m_pct": within_10,
            }
        )

    if plot_path is not None:
        _render_mc_plot(regimes_out, plot_path)

    return {
        "trials_per_regime": trials_per_regime,
        "regimes": regimes_out,
        "nominal_covariance": nominal_cov,
        "plot_path": str(plot_path) if plot_path else None,
    }


def _render_mc_plot(regimes: list[dict[str, Any]], plot_path: Path) -> None:
    """Render a clean, high-contrast PNG bar+threshold chart for Monte Carlo sweep."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 340
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    left, right, top, bottom = 70, 720, 48, 285
    max_y = max(14.0, max(r["p90_m"] for r in regimes) * 1.15)

    def y_px(val: float) -> int:
        return int(bottom - (val / max_y) * (bottom - top))

    # Gridlines & axes
    for tick in (0, 5, 10, 15, 20):
        if tick > max_y:
            continue
        yp = y_px(float(tick))
        cv2.line(img, (left, yp), (right, yp), (232, 236, 240), 1)
        cv2.putText(img, f"{tick}m", (22, yp + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (71, 85, 105), 1)

    cv2.line(img, (left, top), (left, bottom), (30, 41, 59), 2)
    cv2.line(img, (left, bottom), (right, bottom), (30, 41, 59), 2)

    # 10m target dashed line
    y10 = y_px(10.0)
    for x in range(left, right, 14):
        cv2.line(img, (x, y10), (min(right, x + 8), y10), (0, 94, 213), 2)
    cv2.putText(
        img, "10m Target", (right - 90, y10 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 94, 213), 1
    )

    # Bars: Mean (blue #0072B2) & P90 (amber #E69F00)
    slot_w = (right - left) // max(1, len(regimes))
    for i, r in enumerate(regimes):
        cx = left + i * slot_w + slot_w // 2
        bw = 36
        ym = y_px(r["mean_m"])
        yp = y_px(r["p90_m"])
        cv2.rectangle(img, (cx - bw - 3, ym), (cx - 3, bottom), (178, 114, 0), -1)
        cv2.rectangle(img, (cx + 3, yp), (cx + bw + 3, bottom), (0, 159, 230), -1)
        cv2.putText(
            img,
            f"{r['mean_m']:.1f}",
            (cx - bw - 2, ym - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 23, 42),
            1,
        )
        cv2.putText(
            img,
            f"{r['p90_m']:.1f}",
            (cx + 4, yp - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 23, 42),
            1,
        )
        cv2.putText(
            img,
            r["regime"],
            (cx - 30, bottom + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (15, 23, 42),
            1,
        )

    cv2.putText(
        img,
        "Georeferencing Monte Carlo Noise Sweep (250 trials/regime)",
        (left, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (15, 23, 42),
        2,
    )
    # Legend
    cv2.rectangle(img, (left, h - 22), (left + 12, h - 10), (178, 114, 0), -1)
    cv2.putText(
        img, "Mean Error (m)", (left + 18, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (15, 23, 42), 1
    )
    cv2.rectangle(img, (left + 150, h - 22), (left + 162, h - 10), (0, 159, 230), -1)
    cv2.putText(
        img, "P90 Error (m)", (left + 168, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (15, 23, 42), 1
    )

    cv2.imwrite(str(plot_path), img)
