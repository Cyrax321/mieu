"""Standardized evaluation metrics for MIEU (retrieval, task, schema, temporal, efficiency)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2 * prec * rec / (prec + rec)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def substring_em(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(ground_truth) in normalize_answer(prediction))


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    return 1.0 if (set(retrieved_ids[:k]) & gold_ids) else 0.0


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    return sum(1 for rid in top_k if rid in gold_ids) / len(top_k)


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: set[str]) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_ids:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved_ids: Sequence[str], gold_ids: set[str]) -> float:
    if not gold_ids:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_ids:
            hits += 1
            sum_prec += hits / rank
    return sum_prec / len(gold_ids)


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    if not gold_ids or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, rid in enumerate(retrieved_ids[:k], start=1)
        if rid in gold_ids
    )
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def audn_macro_f1(pred_ops: Sequence[str], gold_ops: Sequence[str]) -> float:
    labels = ("ADD", "UPDATE", "DELETE", "NOOP")
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for p, g in zip(pred_ops, gold_ops) if p == lbl and g == lbl)
        fp = sum(1 for p, g in zip(pred_ops, gold_ops) if p == lbl and g != lbl)
        fn = sum(1 for p, g in zip(pred_ops, gold_ops) if p != lbl and g == lbl)
        if tp + fp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-9, prec + rec))
    return sum(f1s) / max(1, len(f1s))


def latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }


def binary_classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> dict[str, float]:
    """Compute accuracy, precision, recall, binary F1, and macro F1."""
    if not y_true:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "binary_f1": 0.0, "macro_f1": 0.0}
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    acc = (tp + tn) / len(y_true)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1_pos = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    prec_neg = tn / max(1, tn + fn)
    rec_neg = tn / max(1, tn + fp)
    f1_neg = (2 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) > 0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "binary_f1": float(f1_pos),
        "macro_f1": float(macro_f1),
    }
