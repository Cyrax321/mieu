"""Loaders for real public human-dialogue datasets (Multi-Session Chat & PersonaChat, train only)."""

from __future__ import annotations

import re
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


def map_msc_rows(rows: list[dict[str, Any]], max_records: int = 8000) -> list[dict[str, Any]]:
    """Map nayohan/multi_session_chat train rows into MemLite SFT/Gate records."""
    records: list[dict[str, Any]] = []
    for conv_idx, row in enumerate(rows):
        conv_id = f"msc_{conv_idx:05d}"
        sessions = row.get("sessions") or row.get("dialog") or []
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
