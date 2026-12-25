"""Zero-network offline regression tests for the 4-stage GougleStyle RecSys pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from eval.metrics import binary_log_loss, expected_calibration_error, ndcg_at_k, recall_at_k
from style_api.app import StyleRecService, create_app
from style_data.multimodal import deterministic_mock_embeddings
from style_data.overlays import build_item_business_overlay, compute_season_fit_score
from style_decision.bandit import LinUCBBandit, ThompsonSamplingBandit
from style_decision.simulator import SimSession, run_decision_simulation
from style_decision.slate_optimizer import CandidateItem, multi_objective_slate_optimize
from style_models.features import CONTEXT_FEATURES, CausalFeatureBuilder
from style_models.ranker import CalibratedLightGBMRanker
from style_models.retrieval import (
    CatalogIndex,
    ImplicitALSRetriever,
    MultiChannelFusionRetriever,
    PopularityRetriever,
    PyTorchTwoTowerRetriever,
    VisualMultimodalRetriever,
)


def _make_synthetic_fixture(n_items: int = 80, n_users: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(7)
    brands = [f"Brand_{i % 8}" for i in range(n_items)]
    titles = [
        ("Winter Down Puffer Jacket" if i % 3 == 0 else "Summer Linen Short Sleeve Tee" if i % 3 == 1 else "Spring Denim Blazer")
        for i in range(n_items)
    ]
    cats = ["Outerwear" if i % 3 == 0 else "Tops" if i % 3 == 1 else "Jackets" for i in range(n_items)]
    items = []
    for i in range(n_items):
        iid = f"ITEM-{i:04d}"
        price = float(25 + (i % 6) * 15)
        ov = build_item_business_overlay(iid, titles[i], cats[i], price)
        ov["in_stock_global"] = i >= 4  # First 4 items globally out-of-stock
        items.append(
            {
                "item_id": iid,
                "title": titles[i],
                "brand": brands[i],
                "category": cats[i],
                "price_usd": price,
                "average_rating": 4.3,
                "rating_number": 50 + i,
                "image_url": "",
                "is_cold_start": i >= n_items - 12,
                **ov,
            }
        )
    items_df = pd.DataFrame(items)
    rows = []
    ts = 1_650_000_000_000
    for u in range(n_users):
        uid = f"U-{u:03d}"
        pref_mod = u % 3
        pool = [i for i in range(4, n_items - 12) if i % 3 == pref_mod]
        chosen = rng.choice(pool, size=8, replace=False)
        for j, idx in enumerate(chosen):
            rows.append(
                {
                    "user_id": uid,
                    "item_id": f"ITEM-{idx:04d}",
                    "rating": 5.0,
                    "timestamp_ms": ts + j * 86_400_000,
                    "month": 10,
                }
            )
    hist_df = pd.DataFrame(rows)
    embs = deterministic_mock_embeddings(items_df["item_id"].tolist(), dim=32)
    return items_df, hist_df, embs


def test_season_overlay_and_hard_stockout_filter() -> None:
    assert compute_season_fit_score("winter", 1) == 1.0
    assert compute_season_fit_score("winter", 8) < 0.2
    assert compute_season_fit_score("summer", 8) == 1.0
    assert compute_season_fit_score("summer", 1) < 0.2

    items_df, hist_df, embs = _make_synthetic_fixture()
    catalog = CatalogIndex(items_df, hist_df, embs)
    pop = PopularityRetriever(catalog)
    als = ImplicitALSRetriever(catalog, factors=16, iterations=8)
    vis = VisualMultimodalRetriever(catalog)
    tt = PyTorchTwoTowerRetriever(catalog, emb_dim=16, epochs=2, batch_size=64)
    fusion = MultiChannelFusionRetriever([(als, 1.0), (vis, 0.9), (tt, 0.85)])

    oos_ids = set(items_df.loc[~items_df["in_stock_global"], "item_id"])
    for ret in (pop, als, vis, tt, fusion):
        recs = ret.recommend("U-001", top_k=20, apply_stock_filter=True)
        rec_ids = {iid for iid, _ in recs}
        assert len(recs) == 20
        assert rec_ids.isdisjoint(oos_ids)


def test_calibrated_lightgbm_ranker_and_metrics() -> None:
    items_df, hist_df, embs = _make_synthetic_fixture()
    fb = CausalFeatureBuilder(items_df, hist_df, embs)
    rng = np.random.default_rng(11)

    rows = []
    for u in range(30):
        uid = f"U-{u:03d}"
        for i in range(4, 34):
            iid = f"ITEM-{i:04d}"
            feats = fb.build_pair_features(uid, iid, month=1, s1_als=float(rng.random()), s1_vis=float(rng.random()))
            label = 1 if (i % 3 == u % 3 and feats["season_fit"] > 0.5) else 0
            rows.append({"user_id": uid, "item_id": iid, "label": label, **feats})
    df = pd.DataFrame(rows)
    tr, va = df.iloc[:600], df.iloc[600:]

    ranker = CalibratedLightGBMRanker(CONTEXT_FEATURES)
    fit_info = ranker.fit(tr, va)
    assert fit_info["val_calibrated_ece"] <= fit_info["val_raw_ece"] + 0.05
    probs = ranker.predict_calibrated(va)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert expected_calibration_error(va["label"].to_numpy(), probs) >= 0.0
    assert binary_log_loss(va["label"].to_numpy(), probs) > 0.0
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 3) == 0.5
    assert ndcg_at_k(["b", "a"], {"b"}, 2) == 1.0


def test_decision_model_bandit_slate_constraints_and_simulator() -> None:
    rng = np.random.default_rng(99)
    linucb = LinUCBBandit(dim=4, alpha=0.4)
    ts = ThompsonSamplingBandit(dim=4, v_scale=0.2)
    x = np.array([0.3, 0.5, 0.9, 1.0])
    _, b0 = linucb.score_and_bonus(x)
    linucb.update(x, 1.0)
    _, b1 = linucb.score_and_bonus(x)
    assert b1 < b0  # Uncertainty shrinks after observing reward
    _ = ts.sample_score(x)
    ts.update(x, 1.0)

    cands = []
    for i in range(25):
        emb = rng.standard_normal(16).astype(np.float32)
        emb /= np.linalg.norm(emb)
        cands.append(
            CandidateItem(
                item_id=f"C-{i}",
                brand="DominantBrand" if i < 12 else f"Brand-{i % 6}",
                calibrated_ctr=0.40 - i * 0.01,
                margin_rate=0.45,
                season_fit=0.9,
                core_size_ratio=1.0,
                is_cold_start=(i >= 20),
                bandit_bonus=0.15 if i >= 20 else 0.02,
                embedding=emb,
            )
        )
    slate = multi_objective_slate_optimize(cands, k=10, max_per_brand=2, min_cold_start_slots=2)
    assert len(slate) == 10
    assert sum(1 for c in slate if c.brand == "DominantBrand") <= 2
    assert sum(1 for c in slate if c.is_cold_start) >= 2

    sessions = [
        SimSession(
            user_id=f"S-{s}",
            month=10,
            candidates=cands,
            context_vectors={c.item_id: np.array([c.calibrated_ctr, 0.2, c.season_fit, float(c.is_cold_start)]) for c in cands},
            oracle_click_probs={c.item_id: max(0.05, c.calibrated_ctr) for c in cands},
        )
        for s in range(15)
    ]
    sim_res = run_decision_simulation(sessions, k=10, seed=42)
    assert len(sim_res) == 4
    lin_row = next(r for r in sim_res if r["policy"] == "linucb_slate")
    assert lin_row["cold_start_impression_share_pct"] >= 15.0


def test_fastapi_serving_endpoints() -> None:
    items_df, hist_df, embs = _make_synthetic_fixture()
    svc = StyleRecService(items_df, hist_df, embs, ranker=None)
    client = TestClient(create_app(svc))

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    rec = client.post("/api/recommend", json={"user_id": "U-001", "month": 1, "top_k": 10, "max_per_brand": 2})
    assert rec.status_code == 200
    body = rec.json()
    assert len(body["items"]) == 10
    assert body["latency_ms"]["total"] < 500.0
    assert body["items"][0]["propensity"] > 0.0
    assert len(body["items"][0]["context_vector"]) == 6

    # Cold-Start User with in-session clicks
    guest = client.post(
        "/api/recommend",
        json={"user_id": "GUEST-NEW-001", "month": 1, "top_k": 10, "session_item_ids": ["ITEM-0010", "ITEM-0013"]},
    )
    assert guest.status_code == 200
    g_body = guest.json()
    assert g_body["is_cold_start_user"] is True
    assert g_body["used_in_session_visual"] is True
    assert len(g_body["items"]) == 10

    # Online Bandit feedback update shrinks uncertainty bonus
    top_item = body["items"][0]
    fb = client.post(
        "/api/feedback",
        json={
            "user_id": "U-001",
            "item_id": top_item["item_id"],
            "reward": 1.0,
            "context_vector": top_item["context_vector"],
        },
    )
    assert fb.status_code == 200
    assert fb.json()["bonus_after"] < fb.json()["bonus_before"]

    sim = client.post("/api/similar-image", json={"item_id": "ITEM-0010", "top_k": 5})
    assert sim.status_code == 200 and len(sim.json()["results"]) == 5
