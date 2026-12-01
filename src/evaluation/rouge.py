"""ROUGE for Turkish summaries.

``rouge_score``'s default tokenizer lowercases with ``str.lower()`` and then drops every
character outside ``[a-z0-9]``, so Turkish words are cut apart and different words can
collide ("ışık" and "şık" both become ``["k"]``). :class:`TurkishTokenizer` tokenizes with
the project's Turkish normalization instead. See ``docs/summarization.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.data.normalization import normalize_text

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


class TurkishTokenizer:
    """Tokenizer for ``rouge_score``: Turkish lowercasing, punctuation removal, split.

    Digits are kept as written (``spell_out_numbers=False``): spelling them out would turn
    one number into several words and inflate n-gram overlap.
    """

    def tokenize(self, text: str) -> list[str]:
        return normalize_text(text, spell_out_numbers=False).split()


def rouge_scores(references: Sequence[str], predictions: Sequence[str]) -> dict[str, Any]:
    """Mean ROUGE-1/2/L precision, recall and F1 (in %) over reference/prediction pairs.

    No stemming (the Porter stemmer is English-only). ``rougeL`` is sentence-level LCS over
    the whole summary.

    Returns:
        ``{"rouge1": {"precision": .., "recall": .., "f1": ..}, ..., "per_example": [...]}``
        where ``per_example`` holds the F1 of each type for every pair.
    """
    from rouge_score import rouge_scorer  # imported lazily: optional dependency

    if len(references) != len(predictions):
        raise ValueError(f"{len(references)} references vs {len(predictions)} predictions")
    if not references:
        raise ValueError("No references to score")
    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), tokenizer=TurkishTokenizer())
    per_example = []
    totals = {t: {"precision": 0.0, "recall": 0.0, "f1": 0.0} for t in ROUGE_TYPES}
    for reference, prediction in zip(references, predictions, strict=True):
        scores = scorer.score(reference, prediction)
        per_example.append({t: 100 * scores[t].fmeasure for t in ROUGE_TYPES})
        for t in ROUGE_TYPES:
            totals[t]["precision"] += scores[t].precision
            totals[t]["recall"] += scores[t].recall
            totals[t]["f1"] += scores[t].fmeasure
    n = len(references)
    result: dict[str, Any] = {
        t: {k: round(100 * v / n, 2) for k, v in totals[t].items()} for t in ROUGE_TYPES
    }
    result["per_example"] = per_example
    return result
