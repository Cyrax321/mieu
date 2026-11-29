"""13-gram contamination firewall against held-out evaluation benchmarks."""

from __future__ import annotations

import re
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def extract_ngrams(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


