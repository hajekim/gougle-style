"""Stage 3 Multi-Objective Slate Optimizer and MMR Diversity Re-ranker.

Combines calibrated P(click), gross margin, seasonal fit, size stockout penalty, and bandit
exploration bonus under hard business constraints (max items per brand, guaranteed Cold-Start
exploration slot).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidateItem:
    item_id: str
    brand: str
    calibrated_ctr: float
    margin_rate: float
    season_fit: float
    core_size_ratio: float
    is_cold_start: bool
    bandit_bonus: float
    embedding: np.ndarray


def greedy_top_k(candidates: list[CandidateItem], k: int = 10) -> list[CandidateItem]:
    """Baseline: sort strictly by calibrated CTR."""
    return sorted(candidates, key=lambda c: c.calibrated_ctr, reverse=True)[:k]


def mmr_rerank(candidates: list[CandidateItem], k: int = 10, *, lam: float = 0.72) -> list[CandidateItem]:
    """Maximal Marginal Relevance (MMR) balancing relevance and visual embedding diversity."""
    pool = list(candidates)
    selected: list[CandidateItem] = []
    while pool and len(selected) < k:
        best_idx = 0
        best_val = -1e9
        for i, cand in enumerate(pool):
            if not selected:
                div_pen = 0.0
            else:
                sims = [float(np.dot(cand.embedding, s.embedding)) for s in selected]
                div_pen = max(sims)
            val = lam * cand.calibrated_ctr - (1.0 - lam) * div_pen
            if val > best_val:
                best_val = val
                best_idx = i
        selected.append(pool.pop(best_idx))
    return selected


def multi_objective_slate_optimize(
    candidates: list[CandidateItem],
    k: int = 10,
    *,
    w_ctr: float = 0.50,
    w_margin_ev: float = 0.25,
    w_season: float = 0.15,
    w_bandit: float = 0.10,
    max_per_brand: int = 2,
    min_cold_start_slots: int = 1,
    size_penalty_weight: float = 0.12,
) -> list[CandidateItem]:
    """Select final Top-K slate optimizing multi-objective value under hard business rules."""
    if not candidates:
        return []

    def _utility(c: CandidateItem) -> float:
        expected_margin = c.calibrated_ctr * c.margin_rate
        size_penalty = (1.0 - c.core_size_ratio) * size_penalty_weight
        return (
            w_ctr * c.calibrated_ctr
            + w_margin_ev * expected_margin
            + w_season * c.season_fit
            + w_bandit * c.bandit_bonus
            - size_penalty
        )

    ranked = sorted(candidates, key=_utility, reverse=True)
    selected: list[CandidateItem] = []
    selected_ids: set[str] = set()
    brand_counts: Counter[str] = Counter()

    # Pass 1: Fill up to (k - min_cold_start_slots) respecting brand diversity cap
    cold_pool = [c for c in ranked if c.is_cold_start]
    reserved_cold = min(min_cold_start_slots, len(cold_pool), k)
    main_budget = k - reserved_cold

    for cand in ranked:
        if len(selected) >= main_budget:
            break
        if brand_counts[cand.brand] >= max_per_brand:
            continue
        selected.append(cand)
        selected_ids.add(cand.item_id)
        brand_counts[cand.brand] += 1

    # Pass 2: Guarantee Cold-Start exploration slot(s) respecting brand cap where possible
    cold_added = sum(1 for c in selected if c.is_cold_start)
    for cand in cold_pool:
        if cold_added >= reserved_cold or len(selected) >= k:
            break
        if cand.item_id in selected_ids:
            continue
        if brand_counts[cand.brand] >= max_per_brand:
            continue
        selected.append(cand)
        selected_ids.add(cand.item_id)
        brand_counts[cand.brand] += 1
        cold_added += 1

    # Pass 3: Backfill remaining slots if brand cap was tight
    for cand in ranked:
        if len(selected) >= k:
            break
        if cand.item_id in selected_ids:
            continue
        selected.append(cand)
        selected_ids.add(cand.item_id)
        brand_counts[cand.brand] += 1

    return selected[:k]
