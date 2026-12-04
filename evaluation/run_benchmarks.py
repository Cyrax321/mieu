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
            model_name, attn_implementation="sdpa"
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
    import gc

    if longmemeval_path and Path(longmemeval_path).exists():
        raw_text = Path(longmemeval_path).read_text(encoding="utf-8")
    else:
        from huggingface_hub import hf_hub_download

        # Download only longmemeval_s_cleaned.json; load_dataset builds all splits including huge longmemeval_m_cleaned.
        cached_file = hf_hub_download(
            repo_id="xiaowu0162/longmemeval-cleaned",
            filename="longmemeval_s_cleaned.json",
            repo_type="dataset",
        )
        raw_text = Path(cached_file).read_text(encoding="utf-8")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    del raw_text

    if max_samples <= 0 or len(data) <= max_samples:
        gc.collect()
        return data

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in data:
        by_type[str(item.get("question_type", "unknown"))].append(item)
    del data

    sampled: list[dict[str, Any]] = []
    per_type = max(1, max_samples // max(1, len(by_type)))
    for qtype in sorted(by_type):
        sampled.extend(by_type[qtype][:per_type])
    del by_type
    gc.collect()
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
    query_lats: list[float] = []
    retrieved_tokens: list[int] = []
    r1s, r5s, r8s, r10s, p5s, mrrs, maps, ndcg10s = [], [], [], [], [], [], [], []
    ans_sub_ems: list[float] = []
    f1s, ems, sub_ems = [], [], []
    cat_f1: dict[str, list[float]] = defaultdict(list)

    for conv_obj in convs[:max_convs]:
        store = SQLiteMemoryStore(":memory:", vector_dim=vector_dim)
        turns = _extract_locomo_turns(conv_obj)
        for idx, (ts, dia_id, text) in enumerate(turns):
            t0 = time.perf_counter()
            emb = embed_fn(text) if embed_fn is not None else None
            store.add_atom(
                MemoryAtom(
                    entity="turn",
                    relation=f"t{idx}",
                    value=text,
                    t_valid=ts,
                    source_turn_id=dia_id,
                ),
                embedding=emb,
            )
            ingest_lats.append((time.perf_counter() - t0) * 1000.0)

        for qa in conv_obj.get("qa", []):
            q = str(qa.get("question", ""))
            gold = str(qa.get("answer", qa.get("adversarial_answer", "")))
            cat = str(qa.get("category", "unknown"))
            gold_ev = parse_evidence_ids(qa.get("evidence"))

            t0 = time.perf_counter()
            q_emb = embed_fn(q) if embed_fn is not None else None
            retrieved_atoms = store.retrieve(
                query=q, query_embedding=q_emb, top_k=max(top_k, 10), include_superseded=True
            )
            mems = [
                f"[ACTIVE since {a.t_valid}] {a.entity} | {a.relation} | {a.value}"
                for a in retrieved_atoms[:top_k]
            ]
            query_lats.append((time.perf_counter() - t0) * 1000.0)

            retrieved_tokens.append(sum(len(m.split()) for m in mems))
            ret_ids = [a.source_turn_id for a in retrieved_atoms if a.source_turn_id]
            if gold_ev:
                r1s.append(recall_at_k(ret_ids, gold_ev, 1))
                r5s.append(recall_at_k(ret_ids, gold_ev, 5))
                r8s.append(recall_at_k(ret_ids, gold_ev, 8))
                r10s.append(recall_at_k(ret_ids, gold_ev, 10))
                p5s.append(precision_at_k(ret_ids, gold_ev, 5))
                mrrs.append(reciprocal_rank(ret_ids, gold_ev))
                maps.append(average_precision(ret_ids, gold_ev))
                ndcg10s.append(ndcg_at_k(ret_ids, gold_ev, 10))
            if qa.get("answer") is not None:
                ans_sub_ems.append(substring_em(" ".join(mems), str(qa["answer"])))

            if answerer is not None:
                pred = answerer.answer(q, mems)
                f1 = token_f1(pred, gold)
                f1s.append(f1)
                ems.append(exact_match(pred, gold))
                sub_ems.append(substring_em(pred, gold))
                cat_f1[cat].append(f1)
        store.close()

    res: dict[str, Any] = {
        "baseline": "B0_bm25_only" if embed_fn is None else "B0_raw_turn_hybrid",
        "num_questions": len(r1s),
        "recall_at_1": float(np.mean(r1s)) if r1s else 0.0,
        "recall_at_5": float(np.mean(r5s)) if r5s else 0.0,
        "recall_at_8": float(np.mean(r8s)) if r8s else 0.0,
        "recall_at_10": float(np.mean(r10s)) if r10s else 0.0,
        "precision_at_5": float(np.mean(p5s)) if p5s else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "map": float(np.mean(maps)) if maps else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "answer_substring_em": float(np.mean(ans_sub_ems)) if ans_sub_ems else 0.0,
        "avg_retrieved_tokens": float(np.mean(retrieved_tokens)) if retrieved_tokens else 0.0,
        "ingest_latency": latency_percentiles(ingest_lats),
        "query_latency": latency_percentiles(query_lats),
    }
    if answerer is not None and f1s:
        res["token_f1"] = float(np.mean(f1s))
        res["exact_match"] = float(np.mean(ems))
        res["substring_em"] = float(np.mean(sub_ems))
        res["category_f1"] = {k: float(np.mean(v)) for k, v in sorted(cat_f1.items())}
    return res


def evaluate_b0_longmemeval_s(
    samples: list[dict[str, Any]],
    embed_fn,
    vector_dim: int,
    answerer: Answerer | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Run Baseline B0 (Raw-Session Hybrid or BM25-only Retrieval) on LongMemEval-S."""
    ingest_lats: list[float] = []
    query_lats: list[float] = []
    retrieved_tokens: list[int] = []
    r1s, r5s, r8s, r10s, p5s, mrrs, maps, ndcg10s = [], [], [], [], [], [], [], []
    ans_sub_ems: list[float] = []
    f1s, ems, sub_ems = [], [], []

    for sample in samples:
        store = SQLiteMemoryStore(":memory:", vector_dim=vector_dim)
        sessions = sample.get("haystack_sessions") or []
        sess_ids = sample.get("haystack_session_ids") or [f"sess_{i}" for i in range(len(sessions))]
        sess_dates = sample.get("haystack_dates") or []

        for idx, sess in enumerate(sessions):
            sid = str(sess_ids[idx]) if idx < len(sess_ids) else f"sess_{idx}"
            raw_dt = str(sess_dates[idx]) if idx < len(sess_dates) else "2025-01-01"
            ts = raw_dt[:10]
            if isinstance(sess, list):
                sess_text = "\n".join(
                    f"{t.get('role', 'user')}: {t.get('content', '')}" if isinstance(t, dict) else str(t)
                    for t in sess
                )
            else:
                sess_text = str(sess)
            if not sess_text.strip():
                continue

            t0 = time.perf_counter()
            emb = embed_fn(sess_text) if embed_fn is not None else None
            store.add_atom(
                MemoryAtom(
                    entity="session",
                    relation=sid,
                    value=sess_text,
                    t_valid=ts,
                    source_turn_id=sid,
                ),
                embedding=emb,
            )
            ingest_lats.append((time.perf_counter() - t0) * 1000.0)

        q = str(sample.get("question", ""))
        gold = str(sample.get("answer", ""))
        gold_ev = {str(x) for x in (sample.get("answer_session_ids") or []) if str(x)}

        t0 = time.perf_counter()
        q_emb = embed_fn(q) if embed_fn is not None else None
        retrieved_atoms = store.retrieve(
            query=q, query_embedding=q_emb, top_k=max(top_k, 10), include_superseded=True
        )
        mems = [
            f"[ACTIVE since {a.t_valid}] {a.entity} | {a.relation} | {a.value}"
            for a in retrieved_atoms[:top_k]
        ]
        query_lats.append((time.perf_counter() - t0) * 1000.0)
        retrieved_tokens.append(sum(len(m.split()) for m in mems))

        ret_ids = list(dict.fromkeys(a.source_turn_id for a in retrieved_atoms if a.source_turn_id))
        if gold_ev:
            r1s.append(recall_at_k(ret_ids, gold_ev, 1))
            r5s.append(recall_at_k(ret_ids, gold_ev, 5))
            r8s.append(recall_at_k(ret_ids, gold_ev, 8))
            r10s.append(recall_at_k(ret_ids, gold_ev, 10))
            p5s.append(precision_at_k(ret_ids, gold_ev, 5))
            mrrs.append(reciprocal_rank(ret_ids, gold_ev))
            maps.append(average_precision(ret_ids, gold_ev))
            ndcg10s.append(ndcg_at_k(ret_ids, gold_ev, 10))
        if gold:
            ans_sub_ems.append(substring_em(" ".join(mems), gold))
        if answerer is not None and gold:
            pred = answerer.answer(q, mems)
            f1s.append(token_f1(pred, gold))
            ems.append(exact_match(pred, gold))
            sub_ems.append(substring_em(pred, gold))
        store.close()

    res: dict[str, Any] = {
        "baseline": "B0_bm25_only" if embed_fn is None else "B0_raw_turn_hybrid",
        "num_questions": len(r1s),
        "recall_at_1": float(np.mean(r1s)) if r1s else 0.0,
        "recall_at_5": float(np.mean(r5s)) if r5s else 0.0,
        "recall_at_8": float(np.mean(r8s)) if r8s else 0.0,
        "recall_at_10": float(np.mean(r10s)) if r10s else 0.0,
        "precision_at_5": float(np.mean(p5s)) if p5s else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "map": float(np.mean(maps)) if maps else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "answer_substring_em": float(np.mean(ans_sub_ems)) if ans_sub_ems else 0.0,
        "avg_retrieved_tokens": float(np.mean(retrieved_tokens)) if retrieved_tokens else 0.0,
        "ingest_latency": latency_percentiles(ingest_lats),
        "query_latency": latency_percentiles(query_lats),
    }
    if answerer is not None and f1s:
        res["token_f1"] = float(np.mean(f1s))
        res["exact_match"] = float(np.mean(ems))
        res["substring_em"] = float(np.mean(sub_ems))
    return res


def evaluate_b1_locomo(
    convs: list[dict[str, Any]],
    embed_fn,
    vector_dim: int,
    core_model: str = "Qwen/Qwen3-0.6B",
    answerer: Answerer | None = None,
    top_k: int = 8,
    max_convs: int = 1,
) -> dict[str, Any]:
    """Run Baseline B1 (Zero-Shot Qwen3-0.6B in MemLitePipeline, gate bypassed)."""
    from mieu.memcore import MemCoreConfig, MemCoreEngine

    engine = MemCoreEngine(core_model, MemCoreConfig(backbone=core_model, max_new_tokens=320))
    valid_json = 0
    total_turns = 0
    ingest_lats: list[float] = []
    query_lats: list[float] = []
    retrieved_tokens: list[int] = []
    any_ev_hits: list[float] = []

    for conv_obj in convs[:max_convs]:
        store = SQLiteMemoryStore(":memory:", vector_dim=vector_dim)
        pipe = MemLitePipeline(
            gate=_AlwaysWriteGate(embed_fn),
            core=engine,
            store=store,
            admission_threshold=0.0,
            use_conflict_reranker=False,
        )
        for ts, dia_id, text in _extract_locomo_turns(conv_obj):
            total_turns += 1
            t0 = time.perf_counter()
            try:
                pipe.ingest_turn(text, ts, turn_id=dia_id)
                valid_json += 1
            except ValueError:
                pass
            ingest_lats.append((time.perf_counter() - t0) * 1000.0)

        for qa in conv_obj.get("qa", []):
            q = str(qa.get("question", ""))
            gold_ev = parse_evidence_ids(qa.get("evidence"))
            t0 = time.perf_counter()
            q_emb = embed_fn(q) if embed_fn is not None else None
            atoms = store.retrieve(q, query_embedding=q_emb, top_k=top_k, include_superseded=True)
            mems = store.query_memory(q, query_embedding=q_emb, top_k=top_k)
            query_lats.append((time.perf_counter() - t0) * 1000.0)
            retrieved_tokens.append(sum(len(m.split()) for m in mems))
            ret_ids = {a.source_turn_id for a in atoms if a.source_turn_id}
            if gold_ev:
                any_ev_hits.append(float(bool(gold_ev & ret_ids)))
        store.close()

    return {
        "baseline": "B1_zeroshot_qwen3_0.6b",
        "num_questions": len(any_ev_hits),
        "json_schema_validity": valid_json / max(1, total_turns),
        "evidence_recall_at_k": float(np.mean(any_ev_hits)) if any_ev_hits else 0.0,
        "avg_retrieved_tokens": float(np.mean(retrieved_tokens)) if retrieved_tokens else 0.0,
        "ingest_latency": latency_percentiles(ingest_lats),
        "query_latency": latency_percentiles(query_lats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-001 Baseline Evaluation Harness")
    parser.add_argument("--baseline", choices=["b0", "b1", "both"], default="b0")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval_s"], default="locomo")
    parser.add_argument("--locomo-path", type=str, default="data/raw/locomo10.json")
    parser.add_argument("--longmemeval-path", type=str, default=None)
    parser.add_argument("--max-convs", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--bm25-only", action="store_true", help="Pure FTS5 BM25 diagnostic")
    parser.add_argument("--use-hash-embedder", action="store_true", help="Offline CPU dry-run embedder")
    parser.add_argument("--answerer-backend", choices=["local_hf", "openai_compat"], default="local_hf")
    parser.add_argument("--answerer-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--output", type=str, default="experiments/results/exp001_baselines.json")
    args = parser.parse_args()

    if args.bm25_only:
        embed_fn = None
        vec_dim = 256
    elif args.use_hash_embedder:
        embed_fn = lambda txt: _hash_dense_embed(txt, dim=256)
        vec_dim = 256
    else:
        hf_emb = HFDenseEmbedder("Alibaba-NLP/gte-modernbert-base")
        embed_fn = hf_emb.embed
        vec_dim = hf_emb.dim

    answerer = (
        None
        if args.retrieval_only
        else Answerer(args.answerer_backend, args.answerer_model, args.api_base)
    )

    report: dict[str, Any] = {"dataset": args.dataset, "retrieval_only": args.retrieval_only}
    if args.dataset == "locomo":
        convs = load_locomo(args.locomo_path, auto_download=True)
        if args.baseline in ("b0", "both"):
            report["b0"] = evaluate_b0_locomo(
                convs, embed_fn, vec_dim, answerer=answerer, top_k=args.top_k, max_convs=args.max_convs
            )
        if args.baseline in ("b1", "both"):
            report["b1"] = evaluate_b1_locomo(
                convs, embed_fn, vec_dim, answerer=answerer, top_k=args.top_k, max_convs=min(2, args.max_convs)
            )
    else:
        samples = load_longmemeval_s(args.longmemeval_path, max_samples=args.max_samples)
        report["num_samples"] = len(samples)
        if args.baseline in ("b0", "both"):
            report["b0"] = evaluate_b0_longmemeval_s(
                samples, embed_fn, vec_dim, answerer=answerer, top_k=args.top_k
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
