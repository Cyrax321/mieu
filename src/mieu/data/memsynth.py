"""Programmatic MemSynth-50K trajectory & DPO hard-negative generator with redundant-fact NOOPs."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from mieu.schema import (
    MemoryAtom,
    MemoryOperation,
    MemoryOperationBatch,
    parse_memory_operations,
    validate_temporal_consistency,
)

_NAMES = ["Alex", "Jordan", "Priya", "Mateo", "Elena", "Sam", "Nadia", "Liam", "Chloe", "Omar"]
_CITIES = ["Austin", "Seattle", "Chicago", "Denver", "Boston", "Toronto", "Berlin", "Tokyo"]
_JOBS = ["ML Engineer", "Product Designer", "Data Scientist", "Backend Developer", "Staff SRE"]
_DIETS = ["vegetarian", "vegan", "gluten-free", "pescatarian", "dairy-free", "keto"]
_PETS = ["golden retriever", "tabby cat", "corgi", "rescue greyhound", "parakeet"]
_HOBBIES = ["rock climbing", "trail running", "ceramic pottery", "chess", "woodworking"]
_NOOP_TURNS = [
    "I'm grabbing a quick coffee right now, be back in five.",
    "Haha that's hilarious, anyway how's the weather over there?",
    "Let me check my calendar for tomorrow afternoon.",
    "Hold on, someone is at the door.",
    "Sounds good, thanks for explaining that!",
    "I just finished lunch, feeling pretty full.",
    "Got it, makes total sense.",
    "Yeah, I'm wrapping up a quick meeting at the moment.",
    "Wait a second, let me switch tabs.",
    "Nice! I'll take a look at that link later tonight.",
    "Traffic is super slow right now on my way home.",
    "Just stretching my legs for a minute.",
]


@dataclass
class SynthStats:
    total_turns: int = 0
    write_turns: int = 0
    noop_chitchat_turns: int = 0
    noop_redundant_turns: int = 0
    add_ops: int = 0
    update_ops: int = 0
    delete_ops: int = 0
    dpo_pairs: int = 0
