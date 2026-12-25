# Experiment 1: Stage 1 Multi-Channel Retrieval Benchmark (Held-Out T4 + 15% Cold-Start)

- Catalog: `12,000` items (`1,541` strict Cold-Start items, `11,952` real garment images encoded via `openclip:ViT-B-32/laion2b_s34b_b79k` on `cached`)
- Evaluated T4 Users: `2,000` (Cold-Start subset: `1,000` users)

| Retriever | Recall@20 | Recall@50 | NDCG@10 | MRR@20 | Cold Recall@20 | Cold Recall@50 | Unique Brands@10 | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `popularity` | 5.37% | 7.61% | 0.0373 | 0.0515 | **0.00%** | **0.00%** | 9.01 | 0.26 ms |
| `implicit_als` | 2.93% | 4.92% | 0.0116 | 0.0133 | **0.00%** | **0.00%** | 8.57 | 0.35 ms |
| `visual_multimodal` | 1.73% | 2.87% | 0.0059 | 0.0078 | **2.35%** | **3.35%** | 7.99 | 1.15 ms |
| `two_tower` | 1.27% | 2.46% | 0.0042 | 0.0055 | **2.10%** | **3.00%** | 8.00 | 0.16 ms |
| `multi_channel_fusion` | 4.16% | 7.69% | 0.0152 | 0.0175 | **1.25%** | **2.70%** | 8.33 | 1.99 ms |
