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


class ContaminationFirewall:
    """Detects and blocks any training example overlapping >=13-grams with held-out evals."""

    def __init__(self, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size
        self._eval_ngrams: set[tuple[str, ...]] = set()

    def index_eval_texts(self, texts: Iterable[str]) -> int:
        """Index held-out evaluation texts. Returns total unique n-grams indexed."""
        for text in texts:
            tokens = normalize_tokens(text)
            self._eval_ngrams.update(extract_ngrams(tokens, self.ngram_size))
        return len(self._eval_ngrams)

    def is_contaminated(self, text: str) -> bool:
        """Return True if text shares any n-gram with indexed eval texts."""
        if not self._eval_ngrams:
            return False
        tokens = normalize_tokens(text)
        ngrams = extract_ngrams(tokens, self.ngram_size)
        return bool(ngrams & self._eval_ngrams)

    def filter_examples(
        self, examples: Iterable[dict], text_key: str = "turn_text"
    ) -> tuple[list[dict], int]:
        """Filter out contaminated examples, returning (clean_list, num_removed)."""
        clean: list[dict] = []
        removed = 0
        for ex in examples:
            if self.is_contaminated(str(ex.get(text_key, ""))):
                removed += 1
            else:
                clean.append(ex)
        return clean, removed
