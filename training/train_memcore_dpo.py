"""Train MemCore-600M with Contrastive Bi-Temporal DPO + SFT Regularization (T4-safe)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from mieu.data.datasets import load_jsonl
from mieu.losses import dpo_with_sft_loss
from mieu.memcore import format_chat_messages
from mieu.schema import MemoryAtom


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dpo_model_and_ref(
    sft_checkpoint: str | Path,
    dpo_cfg: dict,
    dtype: torch.dtype,
    device: str,
):
    """Materialize pi_SFT before attaching fresh DPO LoRA so disable_adapter() == pi_SFT."""
