"""Standard ranking, Cold-Start, seasonal fit, brand diversity, and calibration metrics."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np


def recall_at_k(recommended: Sequence[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in ground_truth)
    return hits / float(len(ground_truth))


def ndcg_at_k(recommended: Sequence[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            dcg += 1.0 / np.log2(rank + 1.0)
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def mrr_at_k(recommended: Sequence[str], ground_truth: set[str], k: int) -> float:
    for rank, item in enumerate(recommended[:k], start=1):
        if item in ground_truth:
            return 1.0 / float(rank)
    return 0.0


def season_fit_at_k(recommended: Sequence[str], item_season_fit: dict[str, float], k: int) -> float:
    top = recommended[:k]
    if not top:
        return 0.0
    return float(np.mean([item_season_fit.get(iid, 0.5) for iid in top]))


def brand_diversity_metrics(recommended: Sequence[str], item_brand: dict[str, str], k: int) -> dict[str, float]:
    top = recommended[:k]
    if not top:
        return {"unique_brands": 0.0, "max_brand_share": 0.0}
    counts = Counter(item_brand.get(iid, "Unknown") for iid in top)
    return {
        "unique_brands": float(len(counts)),
        "max_brand_share": float(max(counts.values()) / len(top)),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (cnt / float(n)) * abs(acc - conf)
    return round(float(ece), 5)


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return round(float(-np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))), 5)


def aggregate_user_metrics(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    row_list = list(rows)
    if not row_list:
        return {}
    keys = row_list[0].keys()
    return {k: round(float(np.mean([r[k] for r in row_list])), 5) for k in keys}
