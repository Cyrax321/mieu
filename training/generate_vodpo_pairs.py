"""On-Policy Verifier-Guided DPO (VO-DPO) Pair Generator for MemCore-600M."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mieu.data.datasets import load_jsonl
from mieu.memcore import MemCoreConfig, MemCoreEngine
from mieu.schema import (
    MemoryAtom,
    parse_memory_operations,
    validate_temporal_consistency,
)


def classify_vodpo_candidate(
    raw_output: str,
    existing_atoms: dict[str, MemoryAtom],
    turn_timestamp: str,
    gold_json: str,
) -> tuple[bool, str | None]:
    """Score one on-policy candidate against verifier & gold transition."""
    try:
        cand_batch = parse_memory_operations(raw_output)
    except ValueError:
