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
