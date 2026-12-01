"""Map-reduce summarization of long transcripts, and a command-line entry point.

Usage:
    python -m src.summarization.summarize --config configs/summarization.yaml \\
        --input transcript.txt [--output summary.json] [--set device=cpu]

The transcript is split into chunks (:mod:`src.summarization.chunking`). A transcript that
fits in one chunk is summarized directly. Otherwise every chunk is summarized, the partial
summaries are grouped into pieces that fit the budget and summarized again, until one piece
remains; that piece gets the final ``combine`` pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import apply_overrides, load_config
from src.summarization.chunking import chunk_text, pack
from src.summarization.models import Summarizer, load_summarizer


@dataclass
class SummaryResult:
    """Final summary plus the intermediate steps (useful for debugging and the demo)."""

    summary: str
    chunks: list[str] = field(default_factory=list)
    # rounds[i] holds the summaries produced in reduce round i (round 0 = one per chunk).
    rounds: list[list[str]] = field(default_factory=list)


def summarize(
    text: str,
    summarizer: Summarizer,
    *,
    max_input_tokens: int,
    overlap_sentences: int = 1,
    max_rounds: int = 4,
) -> SummaryResult:
    """Summarize ``text`` of any length with ``summarizer``.

    Args:
        text: Transcript (whitespace is normalized).
        summarizer: Backend providing ``count_tokens`` and ``generate``.
        max_input_tokens: Token budget for the text part of each model call.
        overlap_sentences: Sentences repeated between consecutive chunks.
        max_rounds: Upper bound on summarize-the-summaries rounds; exceeded only when the
            partial summaries stop getting shorter.

    Returns:
        A :class:`SummaryResult`; its ``summary`` is ``""`` for empty input.
    """
    chunks = chunk_text(
        text, max_input_tokens, summarizer.count_tokens, overlap_sentences=overlap_sentences
    )
    if not chunks:
        return SummaryResult(summary="")
    if len(chunks) == 1:
        return SummaryResult(summary=summarizer.generate(chunks[0], "single"), chunks=chunks)

    result = SummaryResult(summary="", chunks=chunks)
    pieces, stage = chunks, "chunk"
    for _ in range(max_rounds):
        partial = [summarizer.generate(piece, stage) for piece in pieces]
        result.rounds.append(partial)
        grouped = pack(partial, max_input_tokens, summarizer.count_tokens, separator="\n\n")
        if len(grouped) == 1:
            result.summary = summarizer.generate(grouped[0], "combine")
            return result
        if len(grouped) >= len(pieces):
            raise RuntimeError(
                f"Partial summaries are not getting shorter ({len(pieces)} pieces -> "
                f"{len(grouped)}); lower generation.max_new_tokens or raise "
                "chunking.max_input_tokens"
            )
        pieces, stage = grouped, "combine"
    raise RuntimeError(
        f"Text still needs {len(pieces)} pieces after {max_rounds} rounds; "
        "raise chunking.max_rounds"
    )


def summarize_with_config(text: str, summarizer: Summarizer, config: dict[str, Any]):
    """:func:`summarize` with the ``chunking`` section of a summarization config."""
    chunking = config["chunking"]
    return summarize(
        text,
        summarizer,
        max_input_tokens=chunking["max_input_tokens"],
        overlap_sentences=chunking.get("overlap_sentences", 1),
        max_rounds=chunking.get("max_rounds", 4),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="configs/summarization*.yaml")
    parser.add_argument("--input", required=True, help="UTF-8 text file with the transcript")
    parser.add_argument("--output", help="Write summary, chunks and partial summaries as JSON")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    config = apply_overrides(load_config(args.config), args.overrides)
    text = Path(args.input).read_text(encoding="utf-8")
    summarizer = load_summarizer(config)
    start = time.perf_counter()
    result = summarize_with_config(text, summarizer, config)
    seconds = time.perf_counter() - start

    sys.stdout.reconfigure(encoding="utf-8")
    print(result.summary)
    print(
        f"\n[{len(result.chunks)} chunk(s), {len(result.rounds)} reduce round(s), {seconds:.1f} s]",
        file=sys.stderr,
    )
    if args.output:
        payload = {**asdict(result), "seconds": round(seconds, 2), "config": config}
        Path(args.output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
