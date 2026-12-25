# Experiment 3: LLM Recommendation Role & Latency/Cost Limits (Live Vertex AI)

- Evaluated Live Sessions: `20` real T4 users (`thinking_budget=0` for minimal latency)

| Mode | NDCG@10 | Recall@10 | Season-Fit@10 | p50 Latency | p95 Latency | Cost / 1M Req (2026) | Cost / 1M Req (2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgbm_only` | **0.3183** | 50.17% | 0.6903 | **1.2 ms** | 1.2 ms | **$0.00** | **$0.00** |
| `llm_direct_top40_lite` | **0.1281** | 16.33% | 0.8147 | **1407.3 ms** | 1557.8 ms | **$1,277.43** | **$1,277.43** |
| `lgbm_plus_gemini_35_lite_rerank` | **0.2710** | 43.67% | 0.8506 | **1323.9 ms** | 1662.8 ms | **$985.59** | **$985.59** |
| `lgbm_plus_gemini_38_flash_rerank` | **0.2621** | 47.83% | 0.8996 | **2908.4 ms** | 4316.4 ms | **$1,770.97** | **$3,541.95** |

## Offline Batch Attribute Tagging (`gemini-3.5-flash-lite`, 20 items/call)
- Tagged items: `20/20` | Latency: `4433.3 ms` | Cost per 10,000 items: **$2.18** (one-time offline ingestion, `0ms` online)
