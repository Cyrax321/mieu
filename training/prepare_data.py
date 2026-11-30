"""Prepare real-heavy MIEU training/validation splits with 13-gram contamination firewall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mieu.data.contamination import ContaminationFirewall
from mieu.data.datasets import split_by_conversation
from mieu.data.memsynth import generate_memsynth_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MIEU training datasets")
    parser.add_argument("--num-conversations", type=int, default=350, help="MemSynth conversations (~20% supplement)")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--eval-dir", type=str, default="data/raw")
    parser.add_argument("--include-real-datasets", action="store_true", help="Mix ~40% MSC, ~25% PersonaChat, ~15% Memalpha-full, ~20% MemSynth")
    parser.add_argument("--mock-real-data", action="store_true", help="Offline fixture mode for MSC/PersonaChat")
