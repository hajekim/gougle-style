"""Calibrated Korean fashion retail business overlays layered onto real Amazon Fashion data.

Explicitly separated from raw dataset columns so offline benchmarks distinguish real user/catalog
signals from calibrated operational overlays (Seoul monthly temperatures, garment seasonality,
size-level stockouts, and item gross margins).
"""

from __future__ import annotations

import hashlib
import re

# Monthly average temperature in Seoul (Celsius, KMA 30-year climatological normal)
SEOUL_MONTHLY_TEMP_C: dict[int, float] = {
    1: -1.9,
    2: 0.7,
    3: 6.1,
    4: 12.6,
    5: 17.8,
    6: 22.2,
    7: 24.9,
    8: 25.9,
    9: 21.2,
    10: 14.8,
    11: 7.2,
    12: 0.4,
}

# Preferred temperature range (min_c, max_c) by inferred garment season class
SEASON_TEMP_RANGES: dict[str, tuple[float, float]] = {
    "winter": (-10.0, 9.0),
    "spring_fall": (8.0, 22.0),
    "summer": (19.0, 35.0),
    "all_season": (-10.0, 35.0),
}

_WINTER_PAT = re.compile(
    r"\b(coat|parka|puffer|down\s+jacket|wool|fleece|cashmere|thermal|winter|beanie|scarf|gloves|sweater|knit|hoodie|turtleneck|boot|boots|flannel|sherpa|trench)\b",
    re.IGNORECASE,
)
_SUMMER_PAT = re.compile(
    r"\b(shorts|sandal|flip\s*flop|swim|bikini|tank\s*top|sleeveless|linen|sundress|summer|crop\s*top|camisole|short\s*sleeve|t-shirt|tee|polo|cap|sunglasses)\b",
    re.IGNORECASE,
)
_SPRING_FALL_PAT = re.compile(
    r"\b(jacket|cardigan|blazer|denim|jeans|chino|trouser|slacks|shirt|blouse|long\s*sleeve|windbreaker|vest|loafers|sneaker|skirt|dress|leggings)\b",
    re.IGNORECASE,
)


def _deterministic_unit(key: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)


def infer_garment_season(title: str, category: str = "") -> str:
    """Infer garment season class from real product title and category text."""
    text = f"{title} {category}"
    if _WINTER_PAT.search(text):
        return "winter"
    if _SUMMER_PAT.search(text):
        return "summer"
    if _SPRING_FALL_PAT.search(text):
        return "spring_fall"
    return "all_season"


def compute_season_fit_score(garment_season: str, month: int) -> float:
    """Compute [0.0, 1.0] seasonal fit score given Seoul's monthly temperature."""
    temp_c = SEOUL_MONTHLY_TEMP_C.get(int(month), 15.0)
    low, high = SEASON_TEMP_RANGES.get(garment_season, (-10.0, 35.0))
    if low <= temp_c <= high:
        return 1.0
    dist = (low - temp_c) if temp_c < low else (temp_c - high)
    # Smooth decay over 15C outside comfort band
    return round(max(0.05, 1.0 - dist / 18.0), 4)


def build_item_business_overlay(item_id: str, title: str, category: str, price_usd: float) -> dict[str, object]:
    """Generate deterministic, calibrated business overlays for a real catalog item."""
    season = infer_garment_season(title, category)
    u_stock = _deterministic_unit(item_id, "global_stock")
    # 5% global stockout (hard-filtered at Stage 1->2)
    in_stock_global = u_stock >= 0.05

    # Size-level availability (S, M, L, XL) where M/L are core sizes
    sizes = {}
    for sz in ("S", "M", "L", "XL"):
        if not in_stock_global:
            sizes[sz] = 0
        else:
            u_sz = _deterministic_unit(f"{item_id}:{sz}", "size_stock")
            # Core sizes M/L have slightly higher stockout probability (~18%) than S/XL (~10%)
            stockout_p = 0.18 if sz in ("M", "L") else 0.10
            sizes[sz] = 0 if u_sz < stockout_p else int(1 + u_sz * 25)

    core_in_stock = sum(1 for sz in ("M", "L") if sizes[sz] > 0) / 2.0
    total_size_ratio = sum(1 for sz in ("S", "M", "L", "XL") if sizes[sz] > 0) / 4.0

    # Gross margin rate [0.22, 0.62] calibrated by price tier
    u_margin = _deterministic_unit(item_id, "margin")
    base_margin = 0.30 if price_usd < 30.0 else (0.42 if price_usd < 80.0 else 0.48)
    margin_rate = round(min(0.65, max(0.20, base_margin + (u_margin - 0.5) * 0.22)), 4)

    return {
        "garment_season": season,
        "in_stock_global": in_stock_global,
        "core_size_ratio": round(core_in_stock, 3),
        "size_availability_ratio": round(total_size_ratio, 3),
        "margin_rate": margin_rate,
    }
