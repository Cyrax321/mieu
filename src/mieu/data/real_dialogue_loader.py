"""Loaders for real public human-dialogue datasets (Multi-Session Chat & PersonaChat, train only)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from mieu.data.contamination import ContaminationFirewall
from mieu.schema import MemoryAtom, MemoryOperation, MemoryOperationBatch

_WORD_RE = re.compile(r"[a-z0-9]+")


def _token_overlap_ratio(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall(a.lower()))
    tb = set(_WORD_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _group_msc_rows_by_dialog(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Group flat nayohan/multi_session_chat rows by dialoug_id into multi-session conversations."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        did = row.get("dialoug_id", row.get("dialogue_id", 0))
        grouped[did].append(row)
    # Sort each group by session_id
    for did in grouped:
        grouped[did].sort(key=lambda r: r.get("session_id", 0))
    return grouped


def map_msc_rows(rows: list[dict[str, Any]], max_records: int = 8000) -> list[dict[str, Any]]:
    """Map nayohan/multi_session_chat train rows into MemLite SFT/Gate records.

    Handles BOTH formats:
    - Flat schema: each row has 'dialogue', 'persona1', 'persona2', 'session_id', 'dialoug_id'
    - Nested schema: each row has 'sessions' list of dicts (legacy/mock format)
    """
    records: list[dict[str, Any]] = []

    # Detect schema: flat (nayohan HF) vs nested (mock/legacy)
    if rows and "sessions" in rows[0]:
        # Legacy nested format
        return _map_msc_nested(rows, max_records)

    # Flat format: group by dialoug_id, then iterate sessions
    grouped = _group_msc_rows_by_dialog(rows)

    for conv_idx, (did, sessions) in enumerate(grouped.items()):
        conv_id = f"msc_{conv_idx:05d}"
        stored_facts: list[str] = []
        existing_atoms: list[dict[str, Any]] = []
        history: list[str] = []

        for s_idx, sess in enumerate(sessions):
            ts = f"2024-{(s_idx % 12) + 1:02d}-01"
            utterances = sess.get("dialogue") or []
            if not isinstance(utterances, list):
                continue
            # Collect persona facts from both speakers
            personas: list[str] = []
            for pkey in ("persona1", "persona2"):
                plist = sess.get(pkey) or []
                if isinstance(plist, list):
                    personas.extend([str(p).strip() for p in plist if str(p).strip()])

            new_facts = [p for p in personas if p not in stored_facts]

            for t_idx, raw_utt in enumerate(utterances):
                text = str(raw_utt).strip()
                if not text:
                    continue

                matched_new = next((f for f in new_facts if _token_overlap_ratio(text, f) >= 0.35), None)
                matched_old = next((f for f in stored_facts if _token_overlap_ratio(text, f) >= 0.45), None)

                if matched_new:
                    op = MemoryOperation(
                        op="ADD",
                        entity="user",
                        relation="persona_fact",
                        value=matched_new,
                        t_valid=ts,
                        episodic_summary=matched_new,
                    )
                    batch = MemoryOperationBatch(operations=[op])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 1,
                            "salience_label": 1,
                            "state_change_label": 1,
                            "skip_type": None,
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                    stored_facts.append(matched_new)
                    new_facts.remove(matched_new)
                    existing_atoms.append(
                        MemoryAtom(
                            atom_id=f"{conv_id}_s{s_idx}_t{t_idx}",
                            entity="user",
                            relation="persona_fact",
                            value=matched_new,
                            t_valid=ts,
                            episodic_summary=matched_new,
                        ).to_dict()
                    )
                elif matched_old:
                    batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 0,
                            "salience_label": 1,
                            "state_change_label": 0,
                            "skip_type": "redundant_fact",
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                else:
                    batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 0,
                            "salience_label": 0,
                            "state_change_label": 0,
                            "skip_type": "low_salience",
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                history.append(text[:512])
                if len(records) >= max_records:
                    return records
    return records


def _map_msc_nested(rows: list[dict[str, Any]], max_records: int = 8000) -> list[dict[str, Any]]:
    """Map legacy nested-sessions MSC format (used by mock data)."""
    records: list[dict[str, Any]] = []
    for conv_idx, row in enumerate(rows):
        conv_id = f"msc_{conv_idx:05d}"
        sessions = row.get("sessions") or []
        if not isinstance(sessions, list):
            continue

        stored_facts: list[str] = []
        existing_atoms: list[dict[str, Any]] = []
        history: list[str] = []

        for s_idx, sess in enumerate(sessions):
            ts = f"2024-{(s_idx % 12) + 1:02d}-01"
            if isinstance(sess, dict):
                utterances = sess.get("dialogue") or sess.get("utterances") or sess.get("turns") or []
                personas = sess.get("personas") or sess.get("memory") or []
            elif isinstance(sess, list):
                utterances = sess
                personas = []
            else:
                continue

            new_facts = [str(p).strip() for p in personas if str(p).strip() and str(p).strip() not in stored_facts]
            for t_idx, utt in enumerate(utterances):
                text = str(utt.get("text", utt) if isinstance(utt, dict) else utt).strip()
                if not text:
                    continue

                matched_new = next((f for f in new_facts if _token_overlap_ratio(text, f) >= 0.35), None)
                matched_old = next((f for f in stored_facts if _token_overlap_ratio(text, f) >= 0.45), None)

                if matched_new:
                    op = MemoryOperation(
                        op="ADD",
                        entity="user",
                        relation="persona_fact",
                        value=matched_new,
                        t_valid=ts,
                        episodic_summary=matched_new,
                    )
                    batch = MemoryOperationBatch(operations=[op])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 1,
                            "salience_label": 1,
                            "state_change_label": 1,
                            "skip_type": None,
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                    stored_facts.append(matched_new)
                    new_facts.remove(matched_new)
                    existing_atoms.append(
                        MemoryAtom(
                            atom_id=f"{conv_id}_s{s_idx}_t{t_idx}",
                            entity="user",
                            relation="persona_fact",
                            value=matched_new,
                            t_valid=ts,
                            episodic_summary=matched_new,
                        ).to_dict()
                    )
                elif matched_old:
                    batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 0,
                            "salience_label": 1,
                            "state_change_label": 0,
                            "skip_type": "redundant_fact",
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                else:
                    batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                    records.append(
                        {
                            "conv_id": conv_id,
                            "turn_idx": len(history),
                            "timestamp": ts,
                            "turn_text": text[:512],
                            "prev_turns": history[-2:],
                            "candidates": existing_atoms[:5],
                            "target_json": batch.to_json(),
                            "is_write": 0,
                            "salience_label": 0,
                            "state_change_label": 0,
                            "skip_type": "low_salience",
                            "has_conflict": 0,
                            "source": "msc",
                        }
                    )
                history.append(text[:512])
                if len(records) >= max_records:
                    return records
    return records


def map_personachat_rows(rows: list[dict[str, Any]], max_records: int = 5000) -> list[dict[str, Any]]:
    """Map AlekseyKorshuk/persona-chat train rows into MemLite SFT/Gate records."""
    records: list[dict[str, Any]] = []
    for conv_idx, row in enumerate(rows):
        conv_id = f"pc_{conv_idx:05d}"
        personality = [str(p).strip() for p in (row.get("personality") or []) if str(p).strip()]
        utterances = row.get("utterances") or []
        if not utterances:
            continue

        last_utt = utterances[-1] if isinstance(utterances[-1], dict) else {}
        dialog = last_utt.get("history") or []
        if isinstance(last_utt.get("candidates"), list) and last_utt["candidates"]:
            dialog = list(dialog) + [str(last_utt["candidates"][-1])]

        stored: set[str] = set()
        existing_atoms: list[dict[str, Any]] = []
        history: list[str] = []
        ts = "2024-06-01"

        for t_idx, raw_text in enumerate(dialog):
            text = str(raw_text).strip()
            if not text:
                continue
            matched = next((p for p in personality if _token_overlap_ratio(text, p) >= 0.35), None)
            if matched and matched not in stored:
                op = MemoryOperation(
                    op="ADD",
                    entity="user",
                    relation="persona_fact",
                    value=matched,
                    t_valid=ts,
                    episodic_summary=matched,
                )
                batch = MemoryOperationBatch(operations=[op])
                records.append(
                    {
                        "conv_id": conv_id,
                        "turn_idx": t_idx,
                        "timestamp": ts,
                        "turn_text": text[:512],
                        "prev_turns": history[-2:],
                        "candidates": existing_atoms[:5],
                        "target_json": batch.to_json(),
                        "is_write": 1,
                        "salience_label": 1,
                        "state_change_label": 1,
                        "skip_type": None,
                        "has_conflict": 0,
                        "source": "personachat",
                    }
                )
                stored.add(matched)
                existing_atoms.append(
                    MemoryAtom(
                        atom_id=f"{conv_id}_t{t_idx}",
                        entity="user",
                        relation="persona_fact",
                        value=matched,
                        t_valid=ts,
                        episodic_summary=matched,
                    ).to_dict()
                )
            elif matched and matched in stored:
                batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                records.append(
                    {
                        "conv_id": conv_id,
                        "turn_idx": t_idx,
                        "timestamp": ts,
                        "turn_text": text[:512],
                        "prev_turns": history[-2:],
                        "candidates": existing_atoms[:5],
                        "target_json": batch.to_json(),
                        "is_write": 0,
                        "salience_label": 1,
                        "state_change_label": 0,
                        "skip_type": "redundant_fact",
                        "has_conflict": 0,
                        "source": "personachat",
                    }
                )
            else:
                batch = MemoryOperationBatch(operations=[MemoryOperation(op="NOOP")])
                records.append(
                    {
                        "conv_id": conv_id,
                        "turn_idx": t_idx,
                        "timestamp": ts,
                        "turn_text": text[:512],
                        "prev_turns": history[-2:],
                        "candidates": existing_atoms[:5],
                        "target_json": batch.to_json(),
                        "is_write": 0,
                        "salience_label": 0,
                        "state_change_label": 0,
                        "skip_type": "low_salience",
                        "has_conflict": 0,
                        "source": "personachat",
                    }
                )
            history.append(text[:512])
            if len(records) >= max_records:
                return records
    return records


def load_real_dialogue_datasets(
    msc_max: int = 8000,
    pc_max: int = 5000,
    firewall: ContaminationFirewall | None = None,
    mock_real_data: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Load train-only MSC and PersonaChat, map to MemLite format, and filter via firewall."""
    if mock_real_data:
        msc_rows = [
            {
                "sessions": [
                    {
                        "personas": ["I love hiking in the mountains.", "I have two golden retrievers."],
                        "dialogue": [
                            "Hey there, how is your week going?",
                            "Pretty good! I love hiking in the mountains on weekends.",
                            "That sounds fun! Do you have any pets?",
                            "Yes, I have two golden retrievers at home.",
                        ],
                    },
                    {
                        "personas": ["I love hiking in the mountains."],
                        "dialogue": [
                            "Still enjoying the outdoors?",
                            "Definitely, I love hiking in the mountains whenever I can.",
                        ],
                    },
                ]
            }
        ]
        pc_rows = [
            {
                "personality": ["I work as a nurse.", "I drink green tea every morning."],
                "utterances": [
                    {
                        "history": [
                            "Hi! What do you do for a living?",
                            "I work as a nurse at a local clinic.",
                            "Nice! Any morning routines?",
                            "I drink green tea every morning before my shift.",
                        ],
                        "candidates": ["Sounds relaxing!"],
                    }
                ],
            }
        ]
    else:
        from datasets import load_dataset

        msc_rows = [dict(r) for r in load_dataset("nayohan/multi_session_chat", split="train")]
        pc_rows = [dict(r) for r in load_dataset("AlekseyKorshuk/persona-chat", split="train")]

    msc_recs = map_msc_rows(msc_rows, max_records=msc_max)
    pc_recs = map_personachat_rows(pc_rows, max_records=pc_max)

    dropped = {"msc_dropped": 0, "pc_dropped": 0}
    if firewall is not None:
        msc_recs, dropped["msc_dropped"] = firewall.filter_examples(msc_recs, text_key="turn_text")
        pc_recs, dropped["pc_dropped"] = firewall.filter_examples(pc_recs, text_key="turn_text")

    return msc_recs, pc_recs, dropped
