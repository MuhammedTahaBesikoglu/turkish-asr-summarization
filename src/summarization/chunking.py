"""Split long transcripts into model-sized pieces at sentence boundaries.

Token counts come from a caller-supplied ``count_tokens`` function (the summarization
model's tokenizer in practice, a word count in tests), so this module needs no ML stack.
See ``docs/summarization.md``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

CountTokens = Callable[[str], int]

# A sentence ends with . ! ? or … (optionally followed by closing quotes/brackets), then
# whitespace, then something that starts a sentence: an uppercase letter (Turkish ones
# included) or an opening quote/bracket. Requiring the uppercase letter avoids splitting
# Turkish ordinals such as "15. yüzyıl" and lowercase continuations after abbreviations.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"”’')»\]]*\s+(?=[\"“‘'(«\[]?[A-ZÇĞİÖŞÜÂÎÛ])")


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences; whitespace inside each sentence is collapsed."""
    text = " ".join(text.split())
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        # Keep closing quotes/brackets with the sentence they end.
        end = match.start() + len(match.group(0).rstrip())
        sentences.append(text[start:end].strip())
        start = match.end()
    sentences.append(text[start:].strip())
    return [s for s in sentences if s]


def split_long_sentence(sentence: str, max_tokens: int, count_tokens: CountTokens) -> list[str]:
    """Split a sentence longer than ``max_tokens`` into consecutive word windows.

    Needed for transcripts without punctuation, which arrive as one huge "sentence". A
    single word longer than ``max_tokens`` is kept as its own (oversized) piece.
    """
    if count_tokens(sentence) <= max_tokens:
        return [sentence]
    pieces: list[str] = []
    window: list[str] = []
    budget = 0
    for word in sentence.split():
        # Per-word counts are summed as a cheap estimate (subword tokenizers split within
        # words), then each window is checked with the real count below.
        cost = count_tokens(word)
        if window and budget + cost > max_tokens:
            pieces.extend(_shrink_to_fit(window, max_tokens, count_tokens))
            window, budget = [], 0
        window.append(word)
        budget += cost
    if window:
        pieces.extend(_shrink_to_fit(window, max_tokens, count_tokens))
    return pieces


def _shrink_to_fit(words: list[str], max_tokens: int, count_tokens: CountTokens) -> list[str]:
    """Return ``words`` as one or more strings that each fit ``max_tokens``."""
    pieces: list[str] = []
    while words:
        end = len(words)
        while end > 1 and count_tokens(" ".join(words[:end])) > max_tokens:
            end -= 1
        pieces.append(" ".join(words[:end]))
        words = words[end:]
    return pieces


def pack(
    units: Sequence[str],
    max_tokens: int,
    count_tokens: CountTokens,
    *,
    separator: str = " ",
    overlap: int = 0,
) -> list[str]:
    """Greedily join consecutive ``units`` into pieces of at most ``max_tokens`` tokens.

    Args:
        units: Sentences (or partial summaries) in order.
        max_tokens: Token budget per piece. A single unit over the budget becomes its own
            piece; split it beforehand if that is not acceptable.
        count_tokens: Token counter applied to the joined text.
        separator: String placed between units.
        overlap: Number of trailing units of a piece repeated at the start of the next one,
            for context across the boundary. Dropped when they do not fit with the next unit.

    Returns:
        The pieces, in order. Every unit appears in at least one piece.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and count_tokens(separator.join([*current, unit])) > max_tokens:
            pieces.append(separator.join(current))
            carried = current[-overlap:] if overlap else []
            while carried and count_tokens(separator.join([*carried, unit])) > max_tokens:
                carried = carried[1:]
            current = [*carried, unit]
        else:
            current.append(unit)
    if current:
        pieces.append(separator.join(current))
    return pieces


def chunk_text(
    text: str, max_tokens: int, count_tokens: CountTokens, *, overlap_sentences: int = 1
) -> list[str]:
    """Split ``text`` into chunks of at most ``max_tokens`` tokens at sentence boundaries.

    Sentences longer than the budget are cut into word windows first. Each chunk starts
    with the last ``overlap_sentences`` sentences of the previous one when they fit.
    Returns ``[]`` for empty text.
    """
    units: list[str] = []
    for sentence in split_sentences(text):
        units.extend(split_long_sentence(sentence, max_tokens, count_tokens))
    return pack(units, max_tokens, count_tokens, overlap=overlap_sentences)
