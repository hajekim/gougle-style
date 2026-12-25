"""FastAPI serving endpoint exposing Stage 1 -> Stage 2 -> Stage 3 (< 50ms core slate)."""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from style_data.overlays import SEOUL_MONTHLY_TEMP_C
from style_decision.bandit import LinUCBBandit
from style_decision.slate_optimizer import CandidateItem, multi_objective_slate_optimize
from style_models.features import CONTEXT_FEATURES, CausalFeatureBuilder
from style_models.ranker import CalibratedLightGBMRanker
from style_models.retrieval import (
    CatalogIndex,
    ImplicitALSRetriever,
    PyTorchTwoTowerRetriever,
    VisualMultimodalRetriever,
)


class RecommendRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    month: int = Field(default=10, ge=1, le=12)
    top_k: int = Field(default=10, ge=1, le=30)
    max_per_brand: int = Field(default=2, ge=1, le=10)
    min_cold_start_slots: int = Field(default=1, ge=0, le=5)
    session_item_ids: list[str] = Field(default_factory=list, max_length=10)


class SimilarImageRequest(BaseModel):
    item_id: str = Field(..., min_length=1)
    top_k: int = Field(default=8, ge=1, le=20)


class FeedbackRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    reward: float = Field(..., ge=0.0, le=1.0)
    context_vector: list[float] = Field(..., min_length=6, max_length=6)


class StyleRecService:
    """In-memory serving bundle wiring Stage 1, Stage 2, and Stage 3."""

    def __init__(
        self,
        items_df: pd.DataFrame,
        history_df: pd.DataFrame,
        embeddings: np.ndarray,
        ranker: CalibratedLightGBMRanker | None = None,
    ) -> None:
        self.catalog = CatalogIndex(items_df, history_df, embeddings)
        self.als = ImplicitALSRetriever(self.catalog, factors=32, iterations=12)
        self.vis = VisualMultimodalRetriever(self.catalog)
        self.tt = PyTorchTwoTowerRetriever(self.catalog, emb_dim=32, epochs=4, batch_size=256)
        self.feat_builder = CausalFeatureBuilder(items_df, history_df, embeddings)
        self.ranker = ranker
        self.bandit = LinUCBBandit(dim=6, alpha=0.35)
        self.bandit_updates = 0
        self.item_meta: dict[str, dict[str, Any]] = {
            str(r.item_id): r._asdict() for r in self.catalog.items_df.itertuples(index=False)
        }

    def _in_session_visual_retrieve(self, session_item_ids: list[str], top_k: int = 120) -> list[tuple[str, float]]:
        idxs = [self.catalog.item_to_idx[iid] for iid in session_item_ids if iid in self.catalog.item_to_idx]
        if not idxs:
            return []
        uvec = self.catalog.embeddings[idxs].mean(axis=0)
        uvec = uvec / max(float(np.linalg.norm(uvec)), 1e-8)
        scores = (self.catalog.embeddings @ uvec).astype(np.float32, copy=True)
        scores[~self.catalog.in_stock_mask] = -1e9
        for i in idxs:
            scores[i] = -1e9
        k = min(top_k, len(scores))
        part = np.argpartition(scores, -k)[-k:]
        ranked = part[np.argsort(scores[part])[::-1]]
        return [(self.catalog.item_ids[int(i)], float(scores[int(i)])) for i in ranked if scores[int(i)] > -1e8]

    def recommend(self, req: RecommendRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        # Single-pass Stage 1 retrieval (zero duplicate channel calls)
        als_recs = self.als.recommend(req.user_id, top_k=120)
        vis_recs = self.vis.recommend(req.user_id, top_k=120)
        tt_recs = self.tt.recommend(req.user_id, top_k=120)
        session_recs = self._in_session_visual_retrieve(req.session_item_ids, top_k=120) if req.session_item_ids else []

        als_map = dict(als_recs)
        vis_map = dict(vis_recs)
        tt_map = dict(tt_recs)
        session_map = dict(session_recs)

        fused_scores: dict[str, float] = defaultdict(float)
        channels: list[tuple[list[tuple[str, float]], float]] = [
            (als_recs, 1.0),
            (vis_recs, 0.9),
            (tt_recs, 0.85),
        ]
        if session_recs:
            channels.append((session_recs, 1.1))
        for recs, weight in channels:
            for rank, (iid, _) in enumerate(recs, start=1):
                fused_scores[iid] += weight / float(60 + rank)
        fused = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:60]
        t_s1 = (time.perf_counter() - t0) * 1000.0

        feat_rows = []
        cand_ids = []
        for iid, f_score in fused:
            cand_ids.append(iid)
            feat_rows.append(
                self.feat_builder.build_pair_features(
                    req.user_id,
                    iid,
                    req.month,
                    s1_als=als_map.get(iid, 0.0),
                    s1_vis=max(vis_map.get(iid, 0.0), session_map.get(iid, 0.0)),
                    s1_tt=tt_map.get(iid, 0.0),
                    s1_fusion=f_score,
                )
            )
        feat_df = pd.DataFrame(feat_rows)
        if self.ranker is not None and not feat_df.empty:
            ctrs = self.ranker.predict_calibrated(feat_df)
        else:
            raw = feat_df["s1_fusion_score"].to_numpy(dtype=np.float64) if not feat_df.empty else np.array([])
            ctrs = 1.0 / (1.0 + np.exp(-raw * 20.0)) if len(raw) else raw
        t_s2 = (time.perf_counter() - t0) * 1000.0 - t_s1

        cands: list[CandidateItem] = []
        ctx_by_item: dict[str, list[float]] = {}
        for idx, iid in enumerate(cand_ids):
            meta = self.item_meta[iid]
            row = feat_rows[idx]
            ctx_vec = np.array(
                [
                    ctrs[idx],
                    row["brand_affinity"],
                    row["season_fit"],
                    row["visual_sim_recent"],
                    row["is_cold_start"],
                    row["core_size_ratio"],
                ],
                dtype=np.float64,
            )
            _, bonus = self.bandit.score_and_bonus(ctx_vec)
            ctx_by_item[iid] = [round(float(v), 5) for v in ctx_vec]
            cands.append(
                CandidateItem(
                    item_id=iid,
                    brand=str(meta["brand"]),
                    calibrated_ctr=float(ctrs[idx]),
                    margin_rate=float(meta["margin_rate"]),
                    season_fit=float(row["season_fit"]),
                    core_size_ratio=float(meta["core_size_ratio"]),
                    is_cold_start=bool(meta["is_cold_start"]),
                    bandit_bonus=bonus,
                    embedding=self.catalog.embeddings[self.catalog.item_to_idx[iid]],
                )
            )

        slate = multi_objective_slate_optimize(
            cands,
            k=req.top_k,
            max_per_brand=req.max_per_brand,
            min_cold_start_slots=req.min_cold_start_slots,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        t_s3 = max(0.0, total_ms - t_s1 - t_s2)

        # Log rank-level softmax propensity over candidate utilities for offline OPE (IPS/DR)
        all_ctrs = np.array([c.calibrated_ctr + 0.1 * c.bandit_bonus for c in cands], dtype=np.float64)
        exp_u = np.exp((all_ctrs - float(np.max(all_ctrs))) * 5.0) if len(all_ctrs) else np.array([])
        denom = float(np.sum(exp_u)) or 1.0
        prop_by_item = {c.item_id: float(exp_u[i] / denom) for i, c in enumerate(cands)}

        return {
            "user_id": req.user_id,
            "is_cold_start_user": req.user_id not in self.catalog.user_to_idx,
            "used_in_session_visual": bool(session_recs),
            "month": req.month,
            "seoul_temp_c": SEOUL_MONTHLY_TEMP_C[req.month],
            "latency_ms": {
                "stage1_retrieval": round(t_s1, 2),
                "stage2_scoring": round(t_s2, 2),
                "stage3_decision": round(t_s3, 2),
                "total": round(total_ms, 2),
            },
            "items": [
                {
                    "rank": r,
                    "item_id": c.item_id,
                    "title": self.item_meta[c.item_id]["title"],
                    "brand": c.brand,
                    "price_usd": self.item_meta[c.item_id]["price_usd"],
                    "garment_season": self.item_meta[c.item_id]["garment_season"],
                    "calibrated_ctr": round(c.calibrated_ctr, 4),
                    "season_fit": round(c.season_fit, 3),
                    "bandit_bonus": round(c.bandit_bonus, 4),
                    "propensity": round(prop_by_item.get(c.item_id, 0.01), 5),
                    "is_cold_start": c.is_cold_start,
                    "context_vector": ctx_by_item[c.item_id],
                }
                for r, c in enumerate(slate, start=1)
            ],
        }

    def record_feedback(self, req: FeedbackRequest) -> dict[str, Any]:
        ctx = np.asarray(req.context_vector, dtype=np.float64)
        _, bonus_before = self.bandit.score_and_bonus(ctx)
        self.bandit.update(ctx, req.reward)
        self.bandit_updates += 1
        _, bonus_after = self.bandit.score_and_bonus(ctx)
        return {
            "status": "updated",
            "user_id": req.user_id,
            "item_id": req.item_id,
            "bandit_updates": self.bandit_updates,
            "bonus_before": round(bonus_before, 5),
            "bonus_after": round(bonus_after, 5),
        }

    def similar_by_image(self, req: SimilarImageRequest) -> dict[str, Any]:
        idx = self.catalog.item_to_idx.get(req.item_id)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Unknown item_id: {req.item_id}")
        qvec = self.catalog.embeddings[idx]
        scores = self.catalog.embeddings @ qvec
        scores[idx] = -1e9
        scores[~self.catalog.in_stock_mask] = -1e9
        k = min(req.top_k, len(scores) - 1)
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return {
            "query_item_id": req.item_id,
            "results": [
                {
                    "item_id": self.catalog.item_ids[int(i)],
                    "title": self.item_meta[self.catalog.item_ids[int(i)]]["title"],
                    "brand": self.item_meta[self.catalog.item_ids[int(i)]]["brand"],
                    "similarity": round(float(scores[int(i)]), 4),
                }
                for i in top_idx
            ],
        }


def create_app(service: StyleRecService) -> FastAPI:
    app = FastAPI(title="GougleStyle Fashion RecSys API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "catalog_items": len(service.catalog.item_ids),
            "in_stock_items": int(service.catalog.in_stock_mask.sum()),
            "features": len(CONTEXT_FEATURES),
        }

    @app.post("/api/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        return service.recommend(req)

    @app.post("/api/similar-image")
    def similar_image(req: SimilarImageRequest) -> dict[str, Any]:
        return service.similar_by_image(req)

    @app.post("/api/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        return service.record_feedback(req)

    return app
