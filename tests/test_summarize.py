"""Tests for the map-reduce driver and prompt handling (no model is loaded)."""

from pathlib import Path

import pytest

from src.config import load_config
from src.summarization.models import STAGES, build_messages, strip_reasoning
from src.summarization.summarize import summarize

REPO = Path(__file__).resolve().parent.parent


class FakeSummarizer:
    """Counts words; "summarizes" by keeping the first ``keep`` words; records calls."""

    def __init__(self, keep: int = 2) -> None:
        self.keep = keep
        self.calls: list[tuple[str, str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, text: str, stage: str) -> str:
        self.calls.append((stage, text))
        return " ".join(text.split()[: self.keep])


def sentences(n: int) -> str:
    return " ".join(f"Cümle {i} biter." for i in range(n))  # 3 words each


def test_short_text_is_summarized_in_one_call() -> None:
    fake = FakeSummarizer()
    result = summarize("Kısa bir metin.", fake, max_input_tokens=50)
    assert fake.calls == [("single", "Kısa bir metin.")]
    assert result.summary == "Kısa bir"
    assert result.chunks == ["Kısa bir metin."]
    assert result.rounds == []


def test_empty_text_makes_no_call() -> None:
    fake = FakeSummarizer()
    assert summarize("   ", fake, max_input_tokens=50).summary == ""
    assert fake.calls == []


def test_long_text_map_then_combine() -> None:
    fake = FakeSummarizer(keep=2)
    result = summarize(sentences(10), fake, max_input_tokens=9, overlap_sentences=0)
    # 10 sentences x 3 words, 9 words per chunk -> 4 chunks, each summarized once.
    assert len(result.chunks) == 4
    assert [stage for stage, _ in fake.calls] == ["chunk"] * 4 + ["combine"]
    assert result.rounds == [["Cümle 0", "Cümle 3", "Cümle 6", "Cümle 9"]]
    # The combine call gets all partial summaries, separated by blank lines.
    assert fake.calls[-1] == ("combine", "Cümle 0\n\nCümle 3\n\nCümle 6\n\nCümle 9")


def test_partial_summaries_are_reduced_in_several_rounds() -> None:
    fake = FakeSummarizer(keep=3)
    # 30 sentences, 9 words per call -> 10 chunks; their 3-word summaries are grouped
    # 3 per call -> 4 summaries -> 2 -> 1 group, which gets the final combine.
    result = summarize(sentences(30), fake, max_input_tokens=9, overlap_sentences=0)
    assert [len(r) for r in result.rounds] == [10, 4, 2]
    stages = [stage for stage, _ in fake.calls]
    assert stages[:10] == ["chunk"] * 10
    assert stages[10:] == ["combine"] * (4 + 2 + 1)
    assert all(fake.count_tokens(text) <= 9 for stage, text in fake.calls if stage != "chunk")


def test_no_progress_raises() -> None:
    fake = FakeSummarizer(keep=100)  # "summary" is as long as its input
    with pytest.raises(RuntimeError, match="not getting shorter"):
        summarize(sentences(4), fake, max_input_tokens=3, overlap_sentences=0)


def test_round_limit_raises() -> None:
    fake = FakeSummarizer(keep=3)
    with pytest.raises(RuntimeError, match="max_rounds"):
        summarize(sentences(30), fake, max_input_tokens=9, overlap_sentences=0, max_rounds=1)


def test_build_messages_fills_placeholder_and_keeps_braces() -> None:
    prompts = {"system": "Sistem.", "single": "Özetle:\n{text}", "chunk": "", "combine": ""}
    messages = build_messages("a {b} c", "single", prompts)
    assert messages == [
        {"role": "system", "content": "Sistem."},
        {"role": "user", "content": "Özetle:\na {b} c"},
    ]
    with pytest.raises(ValueError, match="placeholder"):
        build_messages("x", "chunk", prompts)
    with pytest.raises(ValueError, match="Unknown stage"):
        build_messages("x", "other", prompts)  # type: ignore[arg-type]


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>\n\n</think>\n\n- madde") == "- madde"
    assert strip_reasoning("  özet  ") == "özet"


@pytest.mark.parametrize("name", ["summarization.yaml", "summarization_mt5.yaml"])
def test_configs_are_consistent(name: str) -> None:
    config = load_config(REPO / "configs" / name)
    assert config["model"]["type"] in ("chat", "seq2seq")
    assert config["chunking"]["max_input_tokens"] > 0
    if config["model"]["type"] == "chat":
        for stage in STAGES:
            assert "{text}" in config["prompts"][stage]
    else:
        assert config["chunking"]["max_input_tokens"] < config["model"]["max_source_tokens"]
