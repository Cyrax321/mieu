"""Train MIEU-M1-Nano (MemGate-149M v2) via Two-Phase Training with Resume & Telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from mieu.data.datasets import MemGateDataset, load_jsonl, make_memgate_collator
from mieu.losses import AsymmetricFocalLoss, MemGateMultiTaskLoss
from mieu.memgate import MemGateConfig, MemGateModel
from mieu.schema import format_gate_input


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calibrate_admission_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    target_recall: float = 0.97,
) -> tuple[float, dict[str, float]]:
    """Select highest threshold tau* achieving >= target_recall (maximizing NOOP skip rate)."""
    probs = np.asarray(val_probs, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    total_pos = int(labels.sum())
    if total_pos == 0 or len(probs) == 0:
        return 0.50, {"recall": 0.0, "precision": 0.0, "skip_rate": 0.0}

    candidates = np.unique(np.concatenate([probs, [0.0, 0.5, 1.0]]))
    best_tau = 0.0
    best_metrics = {"recall": 1.0, "precision": float(total_pos / len(probs)), "skip_rate": 0.0}

    for tau in np.sort(candidates)[::-1]:
        preds = (probs >= tau).astype(np.int64)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        recall = tp / total_pos
        if recall >= target_recall:
            best_tau = float(tau)
            precision = tp / max(1, tp + fp)
            skip_rate = float((preds == 0).sum() / len(probs))
            best_metrics = {"recall": recall, "precision": precision, "skip_rate": skip_rate}
            break

    return best_tau, best_metrics


@torch.inference_mode()
def precompute_teacher_cls(
    model: MemGateModel, loader: DataLoader, device: str
) -> torch.Tensor:
    """Precompute frozen pretrained 768-d CLS embeddings indexed by dataset row."""
    model.eval()
