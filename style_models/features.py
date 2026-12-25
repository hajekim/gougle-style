"""Strictly causal (<= t-1) cross-feature engineering for Stage 2 fashion ranking.

Separates:
  - BASIC_FEATURES: Stage 1 scores + static item stats (no seasonal/brand/size/LLM context)
  - CONTEXT_FEATURES: Brand affinity, category affinity, price elasticity, Seoul temp/season fit,
    size availability, recent visual similarity, and offline LLM style/TPO match
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

from style_data.overlays import SEOUL_MONTHLY_TEMP_C, compute_season_fit_score

BASIC_FEATURES: list[str] = [
    "s1_als_score",
    "s1_vis_score",
    "s1_tt_score",
    "s1_fusion_score",
    "item_pop_log",
    "item_price_log",
    "item_avg_rating",
    "item_rating_num_log",
]

CONTEXT_FEATURES: list[str] = BASIC_FEATURES + [
    "brand_affinity",
    "category_affinity",
    "price_ratio_to_user",
    "season_fit",
    "seoul_temp_c",
    "core_size_ratio",
    "size_availability_ratio",
    "visual_sim_recent",
    "is_cold_start",
    "llm_style_match",
    "llm_temp_band_fit",
]


def _extract_style_tokens(title: str, category: str) -> set[str]:
    """Deterministic style/TPO tag fallback when live LLM offline tags are absent."""
    low = f"{title} {category}".lower()
    tags: set[str] = set()
    for kw, tag in (
        ("casual", "casual"),
        ("formal", "formal"),
        ("office", "office"),
        ("dress", "dressy"),
        ("sport", "athleisure"),
        ("running", "athleisure"),
        ("gym", "athleisure"),
        ("yoga", "athleisure"),
        ("denim", "street_denim"),
        ("jean", "street_denim"),
        ("hoodie", "street"),
        ("oversize", "street"),
        ("minimal", "minimal"),
        ("classic", "classic"),
        ("slim", "slim_fit"),
        ("loose", "relaxed_fit"),
        ("cotton", "natural_fabric"),
        ("linen", "natural_fabric"),
        ("wool", "warm_fabric"),
        ("fleece", "warm_fabric"),
        ("leather", "leather"),
    ):
        if kw in low:
            tags.add(tag)
    return tags or {"everyday"}


class CausalFeatureBuilder:
    """Builds strictly causal user-item cross-features using ONLY history prior to target window."""

    def __init__(
        self,
        items_df: pd.DataFrame,
        history_df: pd.DataFrame,
        embeddings: np.ndarray,
        llm_tags_map: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.items_df = items_df.reset_index(drop=True)
        self.item_to_idx: dict[str, int] = {
            str(iid): i for i, iid in enumerate(self.items_df["item_id"].astype(str))
        }
        self.embeddings = embeddings.astype(np.float32)

        self.item_brand: dict[str, str] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["brand"].astype(str))
        )
        self.item_cat: dict[str, str] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["category"].astype(str))
        )
        self.item_price: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["price_usd"].astype(float))
        )
        self.item_rating: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["average_rating"].astype(float))
        )
        self.item_rating_num: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), np.log1p(self.items_df["rating_number"].astype(float)))
        )
        self.item_season: dict[str, str] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["garment_season"].astype(str))
        )
        self.item_core_size: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["core_size_ratio"].astype(float))
        )
        self.item_size_ratio: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["size_availability_ratio"].astype(float))
        )
        self.item_cold: dict[str, float] = dict(
            zip(self.items_df["item_id"].astype(str), self.items_df["is_cold_start"].astype(float))
        )

        # Offline LLM-enriched style tags & temperature comfort bands (or deterministic fallback)
        self.item_style_tags: dict[str, set[str]] = {}
        self.item_temp_band: dict[str, tuple[float, float]] = {}
        llm_tags_map = llm_tags_map or {}
        for row in self.items_df.itertuples(index=False):
            iid = str(row.item_id)
            if iid in llm_tags_map:
                entry = llm_tags_map[iid]
                tags = set(entry.get("style_tags") or []) | set(entry.get("tpo_tags") or [])
                self.item_style_tags[iid] = tags or _extract_style_tokens(str(row.title), str(row.category))
                self.item_temp_band[iid] = (
                    float(entry.get("temp_min_c", -5.0)),
                    float(entry.get("temp_max_c", 30.0)),
                )
            else:
                self.item_style_tags[iid] = _extract_style_tokens(str(row.title), str(row.category))
                s = str(row.garment_season)
                if s == "winter":
                    self.item_temp_band[iid] = (-10.0, 9.0)
                elif s == "summer":
                    self.item_temp_band[iid] = (19.0, 35.0)
                elif s == "spring_fall":
                    self.item_temp_band[iid] = (8.0, 22.0)
                else:
                    self.item_temp_band[iid] = (-5.0, 32.0)

        # Strictly causal user profiles built ONLY from history_df
        pop_counts = history_df["item_id"].astype(str).value_counts()
        self.item_pop_log: dict[str, float] = {str(k): float(np.log1p(v)) for k, v in pop_counts.items()}

        self.user_brands: dict[str, Counter[str]] = defaultdict(Counter)
        self.user_cats: dict[str, Counter[str]] = defaultdict(Counter)
        self.user_prices: dict[str, list[float]] = defaultdict(list)
        self.user_styles: dict[str, Counter[str]] = defaultdict(Counter)
        self.user_recent_vecs: dict[str, np.ndarray] = {}

        tmp_items: dict[str, list[int]] = defaultdict(list)
        for row in history_df.sort_values("timestamp_ms").itertuples(index=False):
            uid = str(row.user_id)
            iid = str(row.item_id)
            if iid not in self.item_to_idx:
                continue
            self.user_brands[uid][self.item_brand[iid]] += 1
            self.user_cats[uid][self.item_cat[iid]] += 1
            self.user_prices[uid].append(self.item_price[iid])
            for tg in self.item_style_tags[iid]:
                self.user_styles[uid][tg] += 1
            tmp_items[uid].append(self.item_to_idx[iid])

        for uid, idxs in tmp_items.items():
            recent = idxs[-8:]
            vec = self.embeddings[recent].mean(axis=0)
            self.user_recent_vecs[uid] = vec / max(float(np.linalg.norm(vec)), 1e-8)

        self.user_price_mean: dict[str, float] = {
            uid: float(np.mean(ps)) for uid, ps in self.user_prices.items() if ps
        }

    def build_pair_features(
        self,
        user_id: str,
        item_id: str,
        month: int,
        *,
        s1_als: float = 0.0,
        s1_vis: float = 0.0,
        s1_tt: float = 0.0,
        s1_fusion: float = 0.0,
    ) -> dict[str, float]:
        b_counts = self.user_brands.get(user_id)
        total_b = sum(b_counts.values()) if b_counts else 0
        brand_aff = (b_counts.get(self.item_brand[item_id], 0) / float(total_b)) if total_b > 0 else 0.0

        c_counts = self.user_cats.get(user_id)
        total_c = sum(c_counts.values()) if c_counts else 0
        cat_aff = (c_counts.get(self.item_cat[item_id], 0) / float(total_c)) if total_c > 0 else 0.0

        u_price = self.user_price_mean.get(user_id, 40.0)
        i_price = self.item_price.get(item_id, 40.0)
        price_ratio = float(np.clip(i_price / max(u_price, 5.0), 0.1, 5.0))

        temp_c = SEOUL_MONTHLY_TEMP_C.get(int(month), 15.0)
        season_fit = compute_season_fit_score(self.item_season.get(item_id, "all_season"), month)

        u_vec = self.user_recent_vecs.get(user_id)
        i_idx = self.item_to_idx[item_id]
        vis_sim = float(np.dot(u_vec, self.embeddings[i_idx])) if u_vec is not None else 0.0

        u_styles = self.user_styles.get(user_id)
        i_styles = self.item_style_tags.get(item_id, set())
        if u_styles and i_styles:
            tot_s = sum(u_styles.values())
            llm_style_match = sum(u_styles.get(t, 0) for t in i_styles) / float(max(tot_s, 1))
        else:
            llm_style_match = 0.0

        lo_t, hi_t = self.item_temp_band.get(item_id, (-5.0, 32.0))
        if lo_t <= temp_c <= hi_t:
            llm_temp_fit = 1.0
        else:
            dist = (lo_t - temp_c) if temp_c < lo_t else (temp_c - hi_t)
            llm_temp_fit = max(0.05, 1.0 - dist / 18.0)

        return {
            "s1_als_score": float(s1_als),
            "s1_vis_score": float(s1_vis),
            "s1_tt_score": float(s1_tt),
            "s1_fusion_score": float(s1_fusion),
            "item_pop_log": float(self.item_pop_log.get(item_id, 0.0)),
            "item_price_log": float(np.log1p(i_price)),
            "item_avg_rating": float(self.item_rating.get(item_id, 4.2)),
            "item_rating_num_log": float(self.item_rating_num.get(item_id, 1.0)),
            "brand_affinity": float(brand_aff),
            "category_affinity": float(cat_aff),
            "price_ratio_to_user": price_ratio,
            "season_fit": float(season_fit),
            "seoul_temp_c": float(temp_c),
            "core_size_ratio": float(self.item_core_size.get(item_id, 1.0)),
            "size_availability_ratio": float(self.item_size_ratio.get(item_id, 1.0)),
            "visual_sim_recent": float(vis_sim),
            "is_cold_start": float(self.item_cold.get(item_id, 0.0)),
            "llm_style_match": float(llm_style_match),
            "llm_temp_band_fit": float(llm_temp_fit),
        }
