"""EXP-001 Baseline Evaluation Harness (B0 Raw-Turn Hybrid, B1 Zero-Shot Qwen3-0.6B)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.metrics import (
    average_precision,
    exact_match,
    latency_percentiles,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    substring_em,
    token_f1,
)
from mieu.pipeline import MemLitePipeline
from mieu.schema import MemoryAtom
from mieu.store import SQLiteMemoryStore

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def _hash_dense_embed(text: str, dim: int = 256) -> np.ndarray:
    """Zero-dependency deterministic fallback embedder for --retrieval-only dry-runs."""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class HFDenseEmbedder:
    """Alibaba-NLP/gte-modernbert-base CLS 768-d L2-normalized embedder for B0."""

    def __init__(self, model_name: str = "Alibaba-NLP/gte-modernbert-base") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name, attn_implementation="sdpa", reference_compile=False
        ).to(self.device)
        self.model.eval()
        self.dim = 768

    def embed(self, text: str) -> np.ndarray:
        import torch

        with torch.inference_mode():
            enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(
                self.device
            )
            out = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            cls = out.last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
