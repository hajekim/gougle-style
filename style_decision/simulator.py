"""Semi-Synthetic Online Bandit Simulator with Position-Based Examination Bias (PBM).

Explicitly labeled as a semi-synthetic simulator (NOT logged-propensity IPS/DR) because organic
e-commerce purchase logs do not contain logged behavior-policy propensities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from style_decision.bandit import LinUCBBandit, ThompsonSamplingBandit
from style_decision.slate_optimizer import (
    CandidateItem,
    greedy_top_k,
    mmr_rerank,
    multi_objective_slate_optimize,
)


@dataclass
class SimSession:
    user_id: str
    month: int
    candidates: list[CandidateItem]
    context_vectors: dict[str, np.ndarray]
    oracle_click_probs: dict[str, float]


def _pbm_examination(rank_1based: int) -> float:
    return float(1.0 / np.log2(rank_1based + 1.0))


def run_decision_simulation(
    sessions: list[SimSession],
    *,
    k: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare Greedy, MMR, LinUCB+Slate, and Thompson+Slate over online interactive rounds."""
    if not sessions:
        return []
    dim = len(next(iter(sessions[0].context_vectors.values())))
    policies = ("greedy_ctr", "mmr_diversity", "linucb_slate", "thompson_slate")
    results: list[dict[str, Any]] = []

    for policy in policies:
        rng = np.random.default_rng(seed)
        linucb = LinUCBBandit(dim=dim, alpha=0.40, reg_lambda=1.0)
        ts = ThompsonSamplingBandit(dim=dim, v_scale=0.22, reg_lambda=1.0, seed=seed)

        total_clicks = 0.0
        total_margin_ev = 0.0
        total_season_fit = 0.0
        total_unique_brands = 0.0
        total_max_brand_share = 0.0
        cold_impressions = 0
        cold_clicks = 0.0
        core_stockout_slots = 0
        total_slots = 0
        cumulative_regret = 0.0

        for sess in sessions:
            cands = sess.candidates
            # Oracle optimal expected clicks for regret reference
            oracle_top = sorted(
                (sess.oracle_click_probs[c.item_id] for c in cands), reverse=True
            )[:k]
            oracle_exp_clicks = sum(p * _pbm_examination(r) for r, p in enumerate(oracle_top, start=1))

            if policy == "greedy_ctr":
                slate = greedy_top_k(cands, k=k)
            elif policy == "mmr_diversity":
                slate = mmr_rerank(cands, k=k, lam=0.72)
            elif policy == "linucb_slate":
                scored_cands = []
                for c in cands:
                    _, bonus = linucb.score_and_bonus(sess.context_vectors[c.item_id])
                    scored_cands.append(
                        CandidateItem(
                            item_id=c.item_id,
                            brand=c.brand,
                            calibrated_ctr=c.calibrated_ctr,
                            margin_rate=c.margin_rate,
                            season_fit=c.season_fit,
                            core_size_ratio=c.core_size_ratio,
                            is_cold_start=c.is_cold_start,
                            bandit_bonus=bonus,
                            embedding=c.embedding,
                        )
                    )
                slate = multi_objective_slate_optimize(
                    scored_cands, k=k, max_per_brand=2, min_cold_start_slots=2
                )
            else:
                scored_cands = []
                for c in cands:
                    sample = ts.sample_score(sess.context_vectors[c.item_id])
                    scored_cands.append(
                        CandidateItem(
                            item_id=c.item_id,
                            brand=c.brand,
                            calibrated_ctr=c.calibrated_ctr,
                            margin_rate=c.margin_rate,
                            season_fit=c.season_fit,
                            core_size_ratio=c.core_size_ratio,
                            is_cold_start=c.is_cold_start,
                            bandit_bonus=sample,
                            embedding=c.embedding,
                        )
                    )
                slate = multi_objective_slate_optimize(
                    scored_cands, k=k, max_per_brand=2, min_cold_start_slots=2
                )

            slate_exp_clicks = 0.0
            brands_in_slate: list[str] = []
            for rank, item in enumerate(slate, start=1):
                exam = _pbm_examination(rank)
                p_click = sess.oracle_click_probs[item.item_id]
                eff_p = min(0.99, max(0.0, p_click * exam))
                slate_exp_clicks += eff_p
                clicked = 1.0 if rng.random() < eff_p else 0.0

                total_clicks += clicked
                total_margin_ev += clicked * item.margin_rate
                total_season_fit += item.season_fit
                brands_in_slate.append(item.brand)
                total_slots += 1
                if item.is_cold_start:
                    cold_impressions += 1
                    cold_clicks += clicked
                if item.core_size_ratio < 0.5:
                    core_stockout_slots += 1

                if policy == "linucb_slate":
                    linucb.update(sess.context_vectors[item.item_id], clicked)
                elif policy == "thompson_slate":
                    ts.update(sess.context_vectors[item.item_id], clicked)

            cumulative_regret += max(0.0, oracle_exp_clicks - slate_exp_clicks)
            uniq_b = len(set(brands_in_slate))
            max_share = max((brands_in_slate.count(b) for b in set(brands_in_slate)), default=0) / max(len(slate), 1)
            total_unique_brands += uniq_b
            total_max_brand_share += max_share

        n_sess = len(sessions)
        results.append(
            {
                "policy": policy,
                "sessions": n_sess,
                "ctr_per_session": round(total_clicks / n_sess, 4),
                "expected_margin_per_session": round(total_margin_ev / n_sess, 4),
                "avg_season_fit@10": round(total_season_fit / max(total_slots, 1), 4),
                "avg_unique_brands@10": round(total_unique_brands / n_sess, 2),
                "avg_max_brand_share@10": round(total_max_brand_share / n_sess, 3),
                "cold_start_impression_share_pct": round(cold_impressions / max(total_slots, 1) * 100.0, 2),
                "cold_start_clicks": int(cold_clicks),
                "core_size_stockout_slot_pct": round(core_stockout_slots / max(total_slots, 1) * 100.0, 2),
                "avg_regret_per_session": round(cumulative_regret / n_sess, 4),
            }
        )
    return results
