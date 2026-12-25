# GougleStyle (`gougle-style`): Hybrid Fashion AI Recommendation System

Companion repository for the 5-part Korean fashion RecSys architecture series (`[구오글스타일 RecSys 1/5]` - `5/5`).

Demonstrates how **Classic ML** (`implicit` ALS, PyTorch Two-Tower, Calibrated LightGBM), **Multimodal Image Embeddings** (OpenCLIP ViT-B-32 / Vertex AI `gemini-embedding-2`), **Decision Models** (LinUCB / Thompson Sampling + Multi-Objective Slate Optimizer), and **LLMs** (Gemini offline attribute tagging + triggered Top-20 outfit reranking) fit together in a leak-free 4-window fashion benchmark.

## Architecture (4-Stage Production Funnel)
1. **Offline / Ingestion (`0ms` online)**: OpenCLIP / Vertex AI multimodal garment embeddings + Gemini batch attribute tagging (seasonality, silhouette, TPO).
2. **Stage 1 — Multi-Channel Retrieval + Hard Stockout Filter (`< 20ms`)**: Weighted RRF fusing Implicit ALS + Visual Multimodal ANN + PyTorch Two-Tower, dropping globally out-of-stock items before scoring.
3. **Stage 2 — Contextual ML Scoring & Calibration (`< 15ms`)**: LightGBM trained on strictly causal (`<= t-1`) cross-features (brand affinity, Seoul monthly temperature/season fit, price elasticity, core-size availability, visual similarity) with Isotonic calibration (ECE/LogLoss) for valid expected-value math.
4. **Stage 3 — Decision Model (`< 5ms`)**: Contextual Bandit (`LinUCB` / `Thompson Sampling`) + Multi-Objective Slate Optimizer (calibrated `CTR × margin`, brand diversity cap `max 2/brand`, guaranteed Cold-Start exploration slots, core-size stockout penalty).
5. **Stage 4 — Optional / Async LLM Layer**: Async 1-line recommendation reasons for finalized Top-10 feed slates (`0ms` TTFB impact), or triggered synchronous Top-20 outfit reranking on PDP / shopping agent calls (`thinking_budget=0`).

## Zero-Billing Local Quickstart
```bash
git clone https://github.com/hajekim/gougle-style.git
cd gougle-style
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Offline zero-network tests (synthetic fixture, no raw data committed)
.venv/bin/pytest tests/ -v
```

## Reproduce the 5 Controlled Benchmarks
Raw Amazon Reviews 2023 (`Clothing_Shoes_and_Jewelry`) data and garment images are excluded via `.gitignore` (`data/`) and fetched on demand:

```bash
# 0. Stream real Clothing_Shoes_and_Jewelry 5-core interactions + metadata -> 4-window parquet
.venv/bin/python -m style_data.dataset_builder --target-catalog-size 80000

# 1. Exp 1: Stage 1 Retrieval (Popularity vs ALS vs OpenCLIP Visual vs Two-Tower vs Fusion)
.venv/bin/python -m eval.run_exp1_retrieval --max-eval-users 2000

# 2. Exp 2: Stage 2 LightGBM Contextual Ranking + Isotonic Calibration (T1 -> T2 -> T3 -> T4)
.venv/bin/python -m eval.run_exp2_ranking

# 3. Exp 4: Stage 3 Decision Model (Greedy vs MMR vs LinUCB+Slate vs Thompson+Slate)
.venv/bin/python -m eval.run_exp4_decision

# 4. Exp 3 & Exp 5 (Live Vertex AI — requires GOOGLE_CLOUD_PROJECT)
.venv/bin/python -m eval.run_exp3_llm_role --project-id="<PROJECT_ID>" --num-sessions 20
.venv/bin/python -m eval.run_exp5_cloud_tco --project-id="<PROJECT_ID>" --sample-size 60
```
