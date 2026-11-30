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
            return cls[0].cpu().numpy().astype(np.float32)


def load_locomo(locomo_path: str | Path, auto_download: bool = True) -> list[dict[str, Any]]:
    path = Path(locomo_path)
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"LoCoMo file not found: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[EXP-001] Downloading LoCoMo -> {path}")
        urllib.request.urlretrieve(LOCOMO_URL, path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_longmemeval_s(
    longmemeval_path: str | Path | None = None,
    max_samples: int = 100,
) -> list[dict[str, Any]]:
    if longmemeval_path and Path(longmemeval_path).exists():
        data = json.loads(Path(longmemeval_path).read_text(encoding="utf-8"))
    else:
        from datasets import load_dataset

        ds = load_dataset("xiaowu0162/longmemeval-cleaned", split="longmemeval_s")
        data = list(ds)

    if max_samples <= 0 or len(data) <= max_samples:
        return data

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in data:
        by_type[str(item.get("question_type", "unknown"))].append(item)

    sampled: list[dict[str, Any]] = []
    per_type = max(1, max_samples // max(1, len(by_type)))
    for qtype in sorted(by_type):
        sampled.extend(by_type[qtype][:per_type])
    return sampled[:max_samples]


def _extract_locomo_turns(conv_obj: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Extract (timestamp, dia_id, formatted_turn_text) from a LoCoMo conversation."""
    conv = conv_obj.get("conversation", {})
    turns: list[tuple[str, str, str]] = []
    sess_keys = sorted(
        [k for k in conv if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1]),
    )
    for sk in sess_keys:
        raw_dt = str(conv.get(f"{sk}_date_time", "2025-01-01"))
        ts = raw_dt[:10]
        for msg in conv.get(sk, []):
            speaker = msg.get("speaker", "user")
            dia_id = str(msg.get("dia_id", ""))
            text = msg.get("text", "")
            if text:
                turns.append((ts, dia_id, f"[{raw_dt}] {speaker}: {text}"))
    return turns


def parse_evidence_ids(raw_evidence: list[str] | None) -> set[str]:
    """Parse LoCoMo evidence list, splitting compound entries like 'D8:6; D9:17'."""
    ids: set[str] = set()
    for item in raw_evidence or []:
        for part in re.split(r"[;,]\s*", str(item)):
            part = part.strip()
            if part:
                ids.add(part)
    return ids


class Answerer:
    """Pluggable frozen answerer LLM (local_hf Qwen3-8B or openai_compat)."""

    def __init__(self, backend: str, model_name: str, api_base: str | None = None) -> None:
        self.backend = backend
        self.model_name = model_name
        if backend == "local_hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float16, device_map="auto"
            )
        elif backend == "openai_compat":
            from openai import OpenAI

            self.client = OpenAI(base_url=api_base) if api_base else OpenAI()
        else:
            raise ValueError(f"Unsupported answerer backend: {backend}")

    def answer(self, question: str, memories: list[str]) -> str:
        context = "\n".join(f"- {m}" for m in memories)
        prompt = (
            "Answer the question concisely using ONLY the retrieved memories below. "
            "If the memories do not contain the answer, say 'I do not know'.\n\n"
            f"Memories:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        if self.backend == "local_hf":
            import torch

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
            return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=128,
        )
        return (resp.choices[0].message.content or "").strip()


class _AlwaysWriteGate:
    """Bypass gate for Baseline B1 (always triggers MemCore)."""

    def __init__(self, embed_fn) -> None:
        self.embed_fn = embed_fn
        self.config = None

    def score_turn(self, gate_input: str) -> tuple[float, np.ndarray]:
        emb = self.embed_fn(gate_input) if self.embed_fn is not None else np.zeros(256, dtype=np.float32)
        return 1.0, emb


def evaluate_b0_locomo(
    convs: list[dict[str, Any]],
    embed_fn,
    vector_dim: int,
    answerer: Answerer | None = None,
    top_k: int = 10,
    max_convs: int = 10,
) -> dict[str, Any]:
    """Run Baseline B0 (Raw-Turn Hybrid or BM25-only Retrieval) on LoCoMo."""
    ingest_lats: list[float] = []
