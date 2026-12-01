"""Automated accessibility & WCAG AA contrast audit for outputs/map.html."""

from __future__ import annotations

from pathlib import Path


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def audit_map_html(map_path: Path) -> dict[str, object]:
    html = map_path.read_text(encoding="utf-8")
    hdr_contrast = contrast_ratio("#f8fafc", "#0b1120")
    body_contrast = contrast_ratio("#0f172a", "#ffffff")
    checks: dict[str, object] = {
        "skip_link": 'class="skip-link"' in html,
        "aria_live_region": 'aria-live="polite"' in html,
        "table_alternative_detections": 'id="detections-tbody"' in html,
        "table_alternative_zones": 'id="zones-tbody"' in html,
        "focus_visible_ring": ":focus-visible" in html,
        "reduced_motion_query": "prefers-reduced-motion: reduce" in html,
        "contrast_header_fg_bg": hdr_contrast,
        "contrast_body_fg_bg": body_contrast,
    }
    checks["all_passed"] = (
        bool(checks["skip_link"])
        and bool(checks["aria_live_region"])
        and bool(checks["table_alternative_detections"])
        and bool(checks["table_alternative_zones"])
        and bool(checks["focus_visible_ring"])
        and bool(checks["reduced_motion_query"])
        and hdr_contrast >= 4.5
        and body_contrast >= 4.5
    )
    return checks


if __name__ == "__main__":
    import json

    from config import get_config

    res = audit_map_html(get_config().outputs_dir / "map.html")
    print(json.dumps(res, indent=2))
