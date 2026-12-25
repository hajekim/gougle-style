"""Multimodal garment embeddings: local OpenCLIP (ViT-B-32 on MPS/CPU) and Vertex AI Gemini Embedding 2."""

from __future__ import annotations

import hashlib
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_item_images(
    items_df: pd.DataFrame,
    image_dir: Path,
    *,
    max_workers: int = 16,
    timeout_s: float = 8.0,
) -> dict[str, Path]:
    """Download real garment thumbnails concurrently and cache by item_id."""
    image_dir.mkdir(parents=True, exist_ok=True)
    cached: dict[str, Path] = {}
    to_fetch: list[tuple[str, str, Path]] = []

    for row in items_df.itertuples(index=False):
        iid = str(row.item_id)
        url = str(row.image_url)
        dst = image_dir / f"{iid}.jpg"
        if dst.exists() and dst.stat().st_size > 256:
            cached[iid] = dst
        elif url.startswith("http"):
            to_fetch.append((iid, url, dst))

    def _fetch_one(iid: str, url: str, dst: Path) -> tuple[str, Path | None]:
        try:
            resp = requests.get(url, timeout=timeout_s)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img.thumbnail((224, 224))
            img.save(dst, format="JPEG", quality=85)
            return iid, dst
        except Exception:
            return iid, None

    if to_fetch:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one, iid, url, dst) for iid, url, dst in to_fetch]
            for fut in as_completed(futs):
                iid, path = fut.result()
                if path is not None:
                    cached[iid] = path
    return cached


def compute_openclip_embeddings(
    items_df: pd.DataFrame,
    image_paths: dict[str, Path],
    out_path: Path,
    *,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    batch_size: int = 128,
    image_weight: float = 0.65,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute L2-normalized multimodal (image + text) embeddings using OpenCLIP on MPS/CPU."""
    import open_clip

    t0 = time.perf_counter()
    device = _select_device()
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()

    n = len(items_df)
    dim = 512
    text_embs = np.zeros((n, dim), dtype=np.float32)
    img_embs = np.zeros((n, dim), dtype=np.float32)
    has_img = np.zeros(n, dtype=bool)

    titles = [
        f"{row.brand} {row.title} {row.category} {row.garment_season}"
        for row in items_df.itertuples(index=False)
    ]

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            toks = tokenizer(titles[start:end]).to(device)
            feats = model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            text_embs[start:end] = feats.cpu().numpy().astype(np.float32)

        # Encode downloaded real garment images in batches
        img_indices: list[int] = []
        img_tensors: list[torch.Tensor] = []

        def _flush_images() -> None:
            if not img_tensors:
                return
            batch_t = torch.stack(img_tensors).to(device)
            feats = model.encode_image(batch_t)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            arr = feats.cpu().numpy().astype(np.float32)
            for idx_pos, vec in zip(img_indices, arr):
                img_embs[idx_pos] = vec
                has_img[idx_pos] = True
            img_indices.clear()
            img_tensors.clear()

        for i, row in enumerate(items_df.itertuples(index=False)):
            p = image_paths.get(str(row.item_id))
            if p is None:
                continue
            try:
                im = Image.open(p).convert("RGB")
                img_tensors.append(preprocess(im))
                img_indices.append(i)
                if len(img_tensors) >= batch_size:
                    _flush_images()
            except (OSError, ValueError):
                continue
        _flush_images()

    fused = np.where(
        has_img[:, None],
        image_weight * img_embs + (1.0 - image_weight) * text_embs,
        text_embs,
    ).astype(np.float32)
    norms = np.linalg.norm(fused, axis=1, keepdims=True)
    fused = fused / np.clip(norms, 1e-8, None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, fused)
    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "model": f"openclip:{model_name}/{pretrained}",
        "device": str(device),
        "num_items": int(n),
        "num_real_images_encoded": int(has_img.sum()),
        "image_coverage_pct": round(float(has_img.mean()) * 100.0, 2),
        "dim": dim,
        "elapsed_s": elapsed_s,
    }
    return fused, stats


def embed_items_vertex_gemini_multimodal(
    items_df: pd.DataFrame,
    image_paths: dict[str, Path],
    *,
    project_id: str,
    location: str = "us-central1",
    model_id: str = "gemini-embedding-2-exp-03-07",
    output_dim: int = 768,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Call live Vertex AI Gemini Embedding 2 on real garment images + text for Exp 5."""
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    client = genai.Client(vertexai=True, project=project_id, location=location)
    vecs: list[np.ndarray] = []
    latencies_ms: list[float] = []
    used_model = model_id
    fallback_models = [model_id, "gemini-embedding-2-preview", "gemini-embedding-001"]

    for row in items_df.itertuples(index=False):
        text_part = f"{row.brand} | {row.title} | {row.category} | season={row.garment_season}"
        img_path = image_paths.get(str(row.item_id))
        contents: Any = text_part
        if img_path is not None and img_path.exists():
            contents = [
                types.Part.from_bytes(data=img_path.read_bytes(), mime_type="image/jpeg"),
                text_part,
            ]

        t0 = time.perf_counter()
        resp = None
        last_err: Exception | None = None
        for candidate in fallback_models:
            try:
                req_contents = contents if "embedding-2" in candidate else text_part
                resp = client.models.embed_content(
                    model=candidate,
                    contents=req_contents,
                    config=types.EmbedContentConfig(output_dimensionality=output_dim),
                )
                used_model = candidate
                break
            except (APIError, OSError, ValueError) as exc:
                last_err = exc
                continue
        if resp is None:
            raise RuntimeError(f"Vertex embedding failed across {fallback_models}: {last_err}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        v = np.asarray(resp.embeddings[0].values, dtype=np.float32)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        vecs.append(v)

    arr = np.vstack(vecs).astype(np.float32)
    stats = {
        "model": used_model,
        "location": location,
        "num_items": len(vecs),
        "dim": int(arr.shape[1]),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "mean_ms": round(float(np.mean(latencies_ms)), 1),
    }
    return arr, stats


def deterministic_mock_embeddings(item_ids: list[str], dim: int = 64) -> np.ndarray:
    """Zero-network deterministic embeddings for offline unit tests."""
    out = np.zeros((len(item_ids), dim), dtype=np.float32)
    for i, iid in enumerate(item_ids):
        seed = int.from_bytes(hashlib.sha256(iid.encode("utf-8")).digest()[:4], "big")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(dim).astype(np.float32)
        out[i] = v / max(float(np.linalg.norm(v)), 1e-8)
    return out
