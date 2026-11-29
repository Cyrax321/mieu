"""Canonical E-R-V-T atomic memory schema, parser, and temporal validator."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

OpType = Literal["ADD", "UPDATE", "DELETE", "NOOP"]
ALLOWED_OPS: tuple[str, ...] = ("ADD", "UPDATE", "DELETE", "NOOP")

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(Z|[+-]\d{2}:\d{2})?)?$")


def format_gate_input(turn_text: str, timestamp: str, prev_turns: list[str] | None = None) -> str:
    """Format Stage-1 sliding context window: [CTX] prev1 | prev2 [TURN] [ts] turn."""
    ctx_list = [t.strip() for t in (prev_turns or [])[-2:] if t and t.strip()]
    turn_part = f"[TURN] [{timestamp}] {turn_text.strip()}" if timestamp else f"[TURN] {turn_text.strip()}"
    if ctx_list:
        return f"[CTX] {' | '.join(ctx_list)} {turn_part}"
    return turn_part


@dataclass
class MemoryAtom:
    """Canonical E-R-V-T atomic memory record with optional episodic fallback."""

    entity: str
    relation: str
    value: str
    t_valid: str
    t_invalid: str | None = None
