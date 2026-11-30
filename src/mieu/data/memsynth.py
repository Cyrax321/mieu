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
            t5 = f"I adopted a {pet} two days ago!"
            resolved5 = _resolve_relative_date(ts5, -2)
            ops5 = [MemoryOperation(op="ADD", entity="user", relation="pet", value=pet, t_valid=resolved5)]
        batch5 = MemoryOperationBatch(operations=ops5)
        cands5 = list(existing.values())[:5]
        if not validate_temporal_consistency(existing, batch5, ts5):
            sft_records.append(
                _make_sft_record(
                    conv_id, 5, ts5, t5, cands5, batch5.to_json(),
                    salience_label=1, state_change_label=1, skip_type=None,
                    state_features=[0.25, 0.05, 0.05], prev_turns=history[-2:],
                )
            )
            for idx, op in enumerate(ops5):
                aid = f"{conv_id}_b{idx}"
                existing[aid] = MemoryAtom(
                    atom_id=aid, entity=op.entity, relation=op.relation, value=op.value,
                    t_valid=op.t_valid, episodic_summary=op.episodic_summary,
                )
            history.append(t5)
            stats.total_turns += 1
            stats.write_turns += 1
            stats.add_ops += len(ops5)

        # Turns 6-8 (chitchat NOOPs, ending with anaphoric prompt)
        emit_chitchat_noop(6, "2025-02-10", rng.choice(_NOOP_TURNS))
        emit_chitchat_noop(7, "2025-03-01", rng.choice(_NOOP_TURNS))
        emit_chitchat_noop(8, "2025-04-18", f"Assistant: Are you still living in {city1}?")

        # Turn 9 (WRITE - Anaphoric UPDATE with relative date "yesterday")
        ts9 = "2025-04-18"
        resolved9 = _resolve_relative_date(ts9, -1)
        t9 = f"No, I moved to {city2} yesterday, though I'm still working as a {job}."
        city_atom_id = next(
            aid for aid, a in existing.items() if a.relation == "lives_in" and a.t_invalid is None
        )
        ops9 = [
            MemoryOperation(
                op="UPDATE",
                target_id=city_atom_id,
                entity="user",
                relation="lives_in",
                value=city2,
                t_valid=resolved9,
            )
        ]
        batch9 = MemoryOperationBatch(operations=ops9)
        cands9 = list(existing.values())[:5]
        if not validate_temporal_consistency(existing, batch9, ts9):
            chosen_json = batch9.to_json()
            parse_memory_operations(chosen_json)
            sft_records.append(
                _make_sft_record(
                    conv_id, 9, ts9, t9, cands9, chosen_json,
                    salience_label=1, state_change_label=1, skip_type=None,
                    has_conflict=True, state_features=[0.85, 0.90, 0.40], prev_turns=history[-2:],
                )
            )
            rejected_batch = MemoryOperationBatch(
                operations=[
                    MemoryOperation(op="ADD", entity="user", relation="lives_in", value=city2, t_valid=resolved9)
                ]
            )
            dpo_records.append(
                {
                    "conv_id": conv_id,
                    "timestamp": ts9,
                    "turn_text": t9,
                    "candidates": [a.to_dict() for a in cands9],
                    "chosen": chosen_json,
                    "rejected": rejected_batch.to_json(),
                }
            )
            existing[city_atom_id].t_invalid = resolved9
            existing[f"{conv_id}_c0"] = MemoryAtom(
                atom_id=f"{conv_id}_c0", entity="user", relation="lives_in", value=city2, t_valid=resolved9
            )
            history.append(t9)
            stats.total_turns += 1
            stats.write_turns += 1
            stats.update_ops += 1
            stats.dpo_pairs += 1
        else:
            stats.rejected_by_verifier += 1

        # Turn 10 (redundant NOOP restating city2), Turn 11 (chitchat NOOP)
        emit_redundant_noop(10, "2025-05-02", f"Yeah, living in {city2} has been great so far.")
        emit_chitchat_noop(11, "2025-05-20", rng.choice(_NOOP_TURNS))

        # Turn 12 (Even convs: Soft DELETE with relative date "last week"; Odd convs: chitchat NOOP)
        if conv_idx % 2 == 0:
            ts12 = "2025-06-01"
            resolved12 = _resolve_relative_date(ts12, -7)
            t12 = f"I stopped following the {diet} diet last week."
            diet_id = next(
                aid for aid, a in existing.items() if a.relation == "diet" and a.t_invalid is None
            )
            ops12 = [MemoryOperation(op="DELETE", target_id=diet_id, t_valid=resolved12, t_invalid=resolved12)]
            batch12 = MemoryOperationBatch(operations=ops12)
            cands12 = list(existing.values())[:5]
            if not validate_temporal_consistency(existing, batch12, ts12):
                sft_records.append(
                    _make_sft_record(
                        conv_id, 12, ts12, t12, cands12, batch12.to_json(),
                        salience_label=1, state_change_label=1, skip_type=None,
                        has_conflict=True, state_features=[0.82, 0.85, 0.35], prev_turns=history[-2:],
                    )
                )
                history.append(t12)
                stats.total_turns += 1
                stats.write_turns += 1
                stats.delete_ops += 1
        else:
            emit_chitchat_noop(12, "2025-06-01", rng.choice(_NOOP_TURNS))

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "memsynth_sft.jsonl").open("w", encoding="utf-8") as f:
            for rec in sft_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with (out / "memsynth_dpo.jsonl").open("w", encoding="utf-8") as f:
            for rec in dpo_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return sft_records, dpo_records, stats


def _make_sft_record(
    conv_id: str,
    turn_idx: int,
    timestamp: str,
    turn_text: str,
    candidates: list[MemoryAtom],
    target_json: str,
    salience_label: int,
    state_change_label: int,
    skip_type: str | None,
    has_conflict: bool = False,
    state_features: list[float] | None = None,
    prev_turns: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "conv_id": conv_id,
        "turn_idx": turn_idx,
        "timestamp": timestamp,
        "turn_text": turn_text,
        "prev_turns": list(prev_turns or []),
        "candidates": [a.to_dict() for a in candidates],
        "target_json": target_json,
        "is_write": int(state_change_label),
        "salience_label": int(salience_label),
        "state_change_label": int(state_change_label),
        "skip_type": skip_type,
        "state_features": list(state_features or [0.0, 0.0, 0.0]),
        "has_conflict": int(has_conflict),
    }
