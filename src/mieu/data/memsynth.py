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
    rejected_by_verifier: int = 0


def _resolve_relative_date(session_iso: str, delta_days: int) -> str:
    return (date.fromisoformat(session_iso) + timedelta(days=delta_days)).isoformat()


def generate_memsynth_dataset(
    num_conversations: int = 500,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], SynthStats]:
    """Generate trajectories with ~29% WRITE / ~54% chitchat NOOP / ~17% redundant-fact NOOP."""
    rng = random.Random(seed)
    sft_records: list[dict[str, Any]] = []
    dpo_records: list[dict[str, Any]] = []
    stats = SynthStats()

    for conv_idx in range(num_conversations):
        name = rng.choice(_NAMES)
        city1, city2 = rng.sample(_CITIES, 2)
        job = rng.choice(_JOBS)
        diet = rng.choice(_DIETS)
        pet = rng.choice(_PETS)
        hobby = rng.choice(_HOBBIES)

        existing: dict[str, MemoryAtom] = {}
        conv_id = f"synth_{conv_idx:05d}"
        history: list[str] = []

        def emit_chitchat_noop(turn_idx: int, ts: str, text: str) -> None:
            batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
            cands = list(existing.values())[:5]
            sft_records.append(
                _make_sft_record(
                    conv_id, turn_idx, ts, text, cands, batch.to_json(),
                    salience_label=0, state_change_label=0, skip_type="low_salience",
                    state_features=[0.12, 0.02, 0.03], prev_turns=history[-2:],
                )
            )
            history.append(text)
            stats.total_turns += 1
            stats.noop_chitchat_turns += 1

        def emit_redundant_noop(turn_idx: int, ts: str, text: str) -> None:
            batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
            cands = list(existing.values())[:5]
            sft_records.append(
                _make_sft_record(
                    conv_id, turn_idx, ts, text, cands, batch.to_json(),
                    salience_label=1, state_change_label=0, skip_type="redundant_fact",
                    state_features=[0.88, 0.05, 0.45], prev_turns=history[-2:],
                )
            )
            history.append(text)
            stats.total_turns += 1
            stats.noop_redundant_turns += 1

        # Turn 1 (WRITE - multi-entity ADD with episodic_summary)
        ts1 = "2025-01-10"
        t1 = f"Hi, I'm {name}. I live in {city1} and work as a {job}."
        ep1 = f"{name} introduced themselves as a {job} living in {city1}."
        ops1 = [
            MemoryOperation(op="ADD", entity="user", relation="name", value=name, t_valid=ts1, episodic_summary=ep1),
            MemoryOperation(op="ADD", entity="user", relation="lives_in", value=city1, t_valid=ts1, episodic_summary=ep1),
            MemoryOperation(op="ADD", entity="user", relation="occupation", value=job, t_valid=ts1, episodic_summary=ep1),
        ]
        batch1 = MemoryOperationBatch(operations=ops1)
        if not validate_temporal_consistency(existing, batch1, ts1):
            sft_records.append(
                _make_sft_record(
                    conv_id, 1, ts1, t1, [], batch1.to_json(),
                    salience_label=1, state_change_label=1, skip_type=None,
                    state_features=[0.0, 0.0, 0.0], prev_turns=[],
                )
            )
            for idx, op in enumerate(ops1):
                aid = f"{conv_id}_a{idx}"
                existing[aid] = MemoryAtom(
                    atom_id=aid, entity=op.entity, relation=op.relation, value=op.value,
                    t_valid=ts1, episodic_summary=ep1,
                )
            history.append(t1)
            stats.total_turns += 1
            stats.write_turns += 1
            stats.add_ops += len(ops1)

        # Turns 2-3 (chitchat NOOPs), Turn 4 (redundant-fact NOOP restating city1/job)
        emit_chitchat_noop(2, "2025-01-12", rng.choice(_NOOP_TURNS))
        emit_chitchat_noop(3, "2025-01-13", rng.choice(_NOOP_TURNS))
        emit_redundant_noop(4, "2025-01-15", f"I still really enjoy living in {city1} and working as a {job}.")

        # Turn 5 (WRITE - ADD diet+hobby or pet)
        ts5 = "2025-02-04"
        if conv_idx % 2 == 0:
            t5 = f"By the way, I follow a {diet} diet and love {hobby}."
            ep5 = f"User shared {diet} diet and {hobby} hobby."
            ops5 = [
                MemoryOperation(op="ADD", entity="user", relation="diet", value=diet, t_valid=ts5, episodic_summary=ep5),
                MemoryOperation(op="ADD", entity="user", relation="hobby", value=hobby, t_valid=ts5, episodic_summary=ep5),
            ]
        else:
