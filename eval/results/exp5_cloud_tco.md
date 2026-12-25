# Experiment 5: Local OpenCLIP vs Live Vertex AI Multimodal Embedding & 1M Req/Mo TCO

- Sample: `60` real garment items with verified JPEG images

| Embedding Engine | Dim | Same-Category P@5 | Same-Season P@5 | Same-Brand P@5 | Encode p50 / Item |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `openclip:ViT-B-32 (local MPS)` | 512 | **52.3%** | **42.3%** | 1.0% | 4.8 ms |
| `vertex:gemini-embedding-2-preview` | 768 | **54.7%** | **47.0%** | 1.3% | 659.3 ms |

## Monthly TCO Matrix (1,000,000 Recommendations / Month)

| Architecture | Serving p95 | Idle Floor | Est. Monthly Cost | Best Fit |
| :--- | :---: | :---: | :---: | :--- |
| Serverless Hybrid (Cloud Run + In-Memory/Firestore + LightGBM + Async 10% LLM) | 35-65 ms | $0 | **$92/mo** | 1만-10만 SKU, 트래픽 변동이 큰 패션 커머스 (유휴 비용 0원) |
| Managed Vector + ML (Cloud Run + Vector Search 2.0 + LightGBM + Triggered 10% LLM) | 45-85 ms | $0 | **$165/mo** | 10만-100만+ SKU, 사용량 기반 ANN 확장 필요 환경 |
| Full Enterprise Managed (Classic Vector Search + Feature Store + BQML Enterprise Slots) | 30-60 ms | $420 | **$680/mo** | 수백만 SKU, 24/7 상시 고QPS 대형 이커머스 (전용 VM 상시 가동 정당화) |
| Pure-LLM Online Rerank (100% Feed Calls via Gemini 3.5-flash-lite) | 1,300-1,700 ms | $0 | **$1,150/mo** | 비권장 (지연·비용 과다; PDP 코디·에이전트 트리거 경로에만 제한 사용) |
