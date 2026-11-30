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
