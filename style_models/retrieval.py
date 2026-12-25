"""Stage 1 Multi-Channel Retrieval with Hard Global Stockout Filter.

Implements 5 comparable retrievers on strictly T1 history:
  1. PopularityRetriever
  2. ImplicitALSRetriever (Collaborative Filtering via implicit ALS)
  3. VisualMultimodalRetriever (OpenCLIP image+text cosine similarity)
  4. PyTorchTwoTowerRetriever (User Tower + Multimodal Item Tower with InfoNCE loss on MPS/CPU)
  5. MultiChannelFusionRetriever (Weighted RRF combining ALS + Visual + Two-Tower)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from implicit.als import AlternatingLeastSquares


class BaseRetriever:
    name: str = "base"

    def recommend(
        self,
        user_id: str,
        top_k: int = 200,
        *,
        exclude_seen: bool = True,
        apply_stock_filter: bool = True,
    ) -> list[tuple[str, float]]:
        raise NotImplementedError


class CatalogIndex:
    """Shared item/user index, T1 interaction history, and global stockout mask."""

    def __init__(self, items_df: pd.DataFrame, t1_df: pd.DataFrame, embeddings: np.ndarray) -> None:
        self.items_df = items_df.reset_index(drop=True)
        self.item_ids: list[str] = self.items_df["item_id"].astype(str).tolist()
        self.item_to_idx: dict[str, int] = {iid: i for i, iid in enumerate(self.item_ids)}
        self.in_stock_mask: np.ndarray = self.items_df["in_stock_global"].to_numpy(dtype=bool)
        self.embeddings: np.ndarray = embeddings.astype(np.float32)

        t1_valid = t1_df[t1_df["item_id"].isin(self.item_to_idx)].copy()
        self.user_ids: list[str] = sorted(t1_valid["user_id"].astype(str).unique().tolist())
        self.user_to_idx: dict[str, int] = {u: i for i, u in enumerate(self.user_ids)}

        self.user_history: dict[str, list[int]] = defaultdict(list)
        for row in t1_valid.sort_values("timestamp_ms").itertuples(index=False):
            self.user_history[str(row.user_id)].append(self.item_to_idx[str(row.item_id)])

        rows = [self.user_to_idx[str(u)] for u in t1_valid["user_id"]]
        cols = [self.item_to_idx[str(i)] for i in t1_valid["item_id"]]
        data = np.ones(len(rows), dtype=np.float32)
        self.user_item_csr = sp.csr_matrix(
            (data, (rows, cols)), shape=(len(self.user_ids), len(self.item_ids)), dtype=np.float32
        )


def _top_k_from_scores(
    scores: np.ndarray,
    catalog: CatalogIndex,
    user_id: str,
    top_k: int,
    *,
    exclude_seen: bool,
    apply_stock_filter: bool,
) -> list[tuple[str, float]]:
    sc = scores.copy()
    if apply_stock_filter:
        sc[~catalog.in_stock_mask] = -1e9
    if exclude_seen:
        seen = catalog.user_history.get(user_id)
        if seen:
            sc[seen] = -1e9
    k = min(top_k, len(sc))
    if k <= 0:
        return []
    part = np.argpartition(sc, -k)[-k:]
    ranked = part[np.argsort(sc[part])[::-1]]
    return [(catalog.item_ids[int(idx)], float(sc[int(idx)])) for idx in ranked if sc[int(idx)] > -1e8]


class PopularityRetriever(BaseRetriever):
    name = "popularity"

    def __init__(self, catalog: CatalogIndex) -> None:
        self.catalog = catalog
        counts = np.asarray(catalog.user_item_csr.sum(axis=0)).ravel().astype(np.float32)
        self.scores = np.log1p(counts)

    def recommend(
        self, user_id: str, top_k: int = 200, *, exclude_seen: bool = True, apply_stock_filter: bool = True
    ) -> list[tuple[str, float]]:
        return _top_k_from_scores(
            self.scores, self.catalog, user_id, top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
        )


class ImplicitALSRetriever(BaseRetriever):
    name = "implicit_als"

    def __init__(
        self, catalog: CatalogIndex, *, factors: int = 64, regularization: float = 0.08, iterations: int = 20
    ) -> None:
        self.catalog = catalog
        self.model = AlternatingLeastSquares(
            factors=factors, regularization=regularization, iterations=iterations, random_state=42
        )
        # implicit expects confidence matrix (users x items)
        self.model.fit(catalog.user_item_csr * 15.0, show_progress=False)
        self.pop_fallback = PopularityRetriever(catalog)

    def score_pair(self, user_id: str, item_id: str) -> float:
        uidx = self.catalog.user_to_idx.get(user_id)
        iidx = self.catalog.item_to_idx.get(item_id)
        if uidx is None or iidx is None:
            return 0.0
        return float(np.dot(self.model.item_factors[iidx], self.model.user_factors[uidx]))

    def recommend(
        self, user_id: str, top_k: int = 200, *, exclude_seen: bool = True, apply_stock_filter: bool = True
    ) -> list[tuple[str, float]]:
        uidx = self.catalog.user_to_idx.get(user_id)
        if uidx is None:
            return self.pop_fallback.recommend(
                user_id, top_k=top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
            )
        user_vec = self.model.user_factors[uidx]
        scores = self.model.item_factors @ user_vec
        return _top_k_from_scores(
            scores, self.catalog, user_id, top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
        )


class VisualMultimodalRetriever(BaseRetriever):
    """Content/Visual ANN retriever using recency-weighted OpenCLIP/Multimodal embeddings."""

    name = "visual_multimodal"

    def __init__(self, catalog: CatalogIndex, *, decay: float = 0.85) -> None:
        self.catalog = catalog
        self.decay = decay
        self.pop_fallback = PopularityRetriever(catalog)

    def _user_visual_vector(self, user_id: str) -> np.ndarray | None:
        hist = self.catalog.user_history.get(user_id)
        if not hist:
            return None
        recent = hist[-10:]
        weights = np.array([self.decay ** (len(recent) - 1 - i) for i in range(len(recent))], dtype=np.float32)
        vec = (self.catalog.embeddings[recent] * weights[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-8)

    def score_pair(self, user_id: str, item_id: str) -> float:
        uvec = self._user_visual_vector(user_id)
        iidx = self.catalog.item_to_idx.get(item_id)
        if uvec is None or iidx is None:
            return 0.0
        return float(np.dot(self.catalog.embeddings[iidx], uvec))

    def recommend(
        self, user_id: str, top_k: int = 200, *, exclude_seen: bool = True, apply_stock_filter: bool = True
    ) -> list[tuple[str, float]]:
        uvec = self._user_visual_vector(user_id)
        if uvec is None:
            return self.pop_fallback.recommend(
                user_id, top_k=top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
            )
        scores = self.catalog.embeddings @ uvec
        return _top_k_from_scores(
            scores, self.catalog, user_id, top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
        )


class _TwoTowerNet(nn.Module):
    def __init__(self, num_users: int, mm_dim: int, num_brands: int, emb_dim: int = 64) -> None:
        super().__init__()
        self.user_id_emb = nn.Embedding(num_users + 1, emb_dim)
        self.user_hist_proj = nn.Linear(mm_dim, emb_dim)
        self.user_mlp = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))

        self.item_mm_proj = nn.Linear(mm_dim, emb_dim)
        self.brand_emb = nn.Embedding(num_brands + 1, 16)
        self.item_mlp = nn.Sequential(nn.Linear(emb_dim + 16 + 1, emb_dim), nn.ReLU(), nn.Linear(emb_dim, emb_dim))

    def encode_user(self, uid: torch.Tensor, hist_mm: torch.Tensor) -> torch.Tensor:
        u = torch.cat([self.user_id_emb(uid), self.user_hist_proj(hist_mm)], dim=-1)
        return F.normalize(self.user_mlp(u), dim=-1)

    def encode_item(self, mm: torch.Tensor, brand_idx: torch.Tensor, price_norm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_mm_proj(mm), self.brand_emb(brand_idx), price_norm.unsqueeze(-1)], dim=-1)
        return F.normalize(self.item_mlp(x), dim=-1)


class PyTorchTwoTowerRetriever(BaseRetriever):
    """Two-Tower neural retriever combining user history + multimodal item tower (InfoNCE loss)."""

    name = "two_tower"

    def __init__(
        self,
        catalog: CatalogIndex,
        *,
        emb_dim: int = 64,
        epochs: int = 8,
        batch_size: int = 512,
        lr: float = 3e-3,
    ) -> None:
        self.catalog = catalog
        torch.manual_seed(42)
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.device = device

        brands = sorted(catalog.items_df["brand"].astype(str).unique().tolist())
        brand_to_idx = {b: i + 1 for i, b in enumerate(brands)}
        self.item_brand_idx = np.array(
            [brand_to_idx.get(str(b), 0) for b in catalog.items_df["brand"]], dtype=np.int64
        )
        prices = np.log1p(catalog.items_df["price_usd"].to_numpy(dtype=np.float32))
        self.item_price_norm = ((prices - prices.mean()) / max(float(prices.std()), 1e-6)).astype(np.float32)

        # Build user mean multimodal profile from T1 history
        num_users = len(catalog.user_ids)
        mm_dim = catalog.embeddings.shape[1]
        self.user_hist_mm = np.zeros((num_users + 1, mm_dim), dtype=np.float32)
        pairs_u: list[int] = []
        pairs_i: list[int] = []
        for uid_str, hist in catalog.user_history.items():
            uidx = catalog.user_to_idx[uid_str]
            u_vec = catalog.embeddings[hist].mean(axis=0)
            self.user_hist_mm[uidx + 1] = u_vec / max(float(np.linalg.norm(u_vec)), 1e-8)
            for item_idx in hist:
                pairs_u.append(uidx + 1)
                pairs_i.append(item_idx)

        self.net = _TwoTowerNet(num_users=num_users, mm_dim=mm_dim, num_brands=len(brands), emb_dim=emb_dim).to(device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        u_arr = np.asarray(pairs_u, dtype=np.int64)
        i_arr = np.asarray(pairs_i, dtype=np.int64)
        rng = np.random.default_rng(42)

        self.net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(u_arr))
            for start in range(0, len(u_arr), batch_size):
                idx = perm[start : start + batch_size]
                if len(idx) < 4:
                    continue
                bu = torch.from_numpy(u_arr[idx]).to(device)
                bi = i_arr[idx]
                b_uhist = torch.from_numpy(self.user_hist_mm[u_arr[idx]]).to(device)
                b_imm = torch.from_numpy(catalog.embeddings[bi]).to(device)
                b_brand = torch.from_numpy(self.item_brand_idx[bi]).to(device)
                b_price = torch.from_numpy(self.item_price_norm[bi]).to(device)

                u_emb = self.net.encode_user(bu, b_uhist)
                i_emb = self.net.encode_item(b_imm, b_brand, b_price)
                logits = (u_emb @ i_emb.T) / 0.12
                labels = torch.arange(len(idx), device=device)
                loss = F.cross_entropy(logits, labels)

                opt.zero_grad()
                loss.backward()
                opt.step()

        # Precompute all item tower embeddings once (enables sub-ms ANN/dot-product serving)
        self.net.eval()
        with torch.no_grad():
            all_mm = torch.from_numpy(catalog.embeddings).to(device)
            all_brand = torch.from_numpy(self.item_brand_idx).to(device)
            all_price = torch.from_numpy(self.item_price_norm).to(device)
            self.item_tower_embs = self.net.encode_item(all_mm, all_brand, all_price).cpu().numpy().astype(np.float32)

            all_u = torch.arange(num_users + 1, device=device)
            all_uhist = torch.from_numpy(self.user_hist_mm).to(device)
            self.user_tower_embs = self.net.encode_user(all_u, all_uhist).cpu().numpy().astype(np.float32)

        self.pop_fallback = PopularityRetriever(catalog)

    def score_pair(self, user_id: str, item_id: str) -> float:
        uidx = self.catalog.user_to_idx.get(user_id)
        iidx = self.catalog.item_to_idx.get(item_id)
        if uidx is None or iidx is None:
            return 0.0
        return float(np.dot(self.item_tower_embs[iidx], self.user_tower_embs[uidx + 1]))

    def recommend(
        self, user_id: str, top_k: int = 200, *, exclude_seen: bool = True, apply_stock_filter: bool = True
    ) -> list[tuple[str, float]]:
        uidx = self.catalog.user_to_idx.get(user_id)
        if uidx is None:
            return self.pop_fallback.recommend(
                user_id, top_k=top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
            )
        scores = self.item_tower_embs @ self.user_tower_embs[uidx + 1]
        return _top_k_from_scores(
            scores, self.catalog, user_id, top_k, exclude_seen=exclude_seen, apply_stock_filter=apply_stock_filter
        )


class MultiChannelFusionRetriever(BaseRetriever):
    """Weighted Reciprocal Rank Fusion across ALS + Visual Multimodal + PyTorch Two-Tower."""

    name = "multi_channel_fusion"

    def __init__(
        self,
        retrievers: list[tuple[BaseRetriever, float]],
        *,
        rrf_k: int = 60,
        per_channel_k: int = 250,
    ) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.per_channel_k = per_channel_k

    def recommend(
        self, user_id: str, top_k: int = 200, *, exclude_seen: bool = True, apply_stock_filter: bool = True
    ) -> list[tuple[str, float]]:
        fused: dict[str, float] = defaultdict(float)
        for ret, weight in self.retrievers:
            recs = ret.recommend(
                user_id,
                top_k=self.per_channel_k,
                exclude_seen=exclude_seen,
                apply_stock_filter=apply_stock_filter,
            )
            for rank, (iid, _) in enumerate(recs, start=1):
                fused[iid] += weight / float(self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]
